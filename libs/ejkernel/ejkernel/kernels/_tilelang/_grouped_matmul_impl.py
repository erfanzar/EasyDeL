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

"""Shared JAX glue for persistent & active-tile Tensor-Core TileLang grouped matmul kernels.

Provides:

* :func:`_get_schedule_ffi` / :func:`_build_schedule` - parallelized single-CTA
  on-device active-tile schedule builder (zero JAX-side cumsum/where/zeros).
* :func:`grouped_matmul_tilelang` - forward-only grouped GEMM with Blackwell
  B300 SMEM-aware 4-stage TMA persistent SM-count execution (``128x256x64`` at
  192 KiB SMEM on 148 SMs / 132 SMs with multi-GPU NCCL reservation),
  high-occupancy ``16x64x64`` (30 KiB SMEM, 6-7 CTAs/SM) sparse MoE decode, and
  optional fused FP32 activation epilogues (``"relu2"``, ``"silu"``, ``"gelu"``,
  ``"swiglu"``, ``"geglu"``).
* :func:`grouped_matmul_trainable_tilelang` - forward + native ``jax.custom_vjp``
  computing ``dlhs`` (reusing the persistent/active-tile forward kernel and
  saved tile schedule with ``not transpose_rhs``), ``drhs`` (persistent
  SM-count Tensor-Core backward kernel with expert-grouped L2 swizzling reusing
  ``GroupStarts``/``GroupEnds``), ``dexisting_out``, and zero-extra-HBM
  ``relu2`` backward via ``d/dx(relu(x)^2) = 2 * sqrt(y)``.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._grouped_matmul_kernel import (
    _GATED_FUSE_ACTS,
    _max_m_tiles,
    _normalize_fuse_act,
    make_act_bwd_prim_func,
    make_act_fwd_prim_func,
    make_fwd_persistent_prim_func,
    make_fwd_prim_func,
    make_rhs_bwd_persistent_prim_func,
    make_rhs_bwd_prim_func,
    make_schedule_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SMEM_BUDGET_BYTES = 160 * 1024
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES = 192 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES = 99 * 1024

_SCHEDULE_CACHE: dict[tuple, callable] = {}
_FWD_CACHE: dict[tuple, callable] = {}
_FWD_PERSISTENT_CACHE: dict[tuple, callable] = {}
_RHS_BWD_CACHE: dict[tuple, callable] = {}
_ACT_FWD_CACHE: dict[tuple, callable] = {}
_ACT_BWD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _get_compute_capability() -> int | None:
    """Return integer NVIDIA compute capability (e.g. 103 for SM103, 90 for SM90), or ``None``."""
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
        return None
    return None


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture.

    Hopper/Blackwell (SM90/SM100+) expose 228 KiB per SM (budgeted to 192 KiB
    leaving 36 KiB headroom for TMA mbarriers and warp-specialization state);
    A100 (SM80) exposes 164 KiB (budgeted to 160 KiB); SM86/SM89 GPUs expose
    100 KiB (budgeted to 99 KiB). Falls back to ``_SMEM_BUDGET_BYTES`` (160 KiB)
    when compute capability cannot be queried.
    """
    cc_int = _get_compute_capability()
    if cc_int is None:
        return _SMEM_BUDGET_BYTES
    if cc_int >= 90:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int == 80:
        return _SMEM_BUDGET_BYTES
    return _SMEM_BUDGET_SMALL_GPU_BYTES


@functools.lru_cache(maxsize=1)
def _get_num_sms() -> int:
    """Return the SM count of the active GPU (cached; defaults to 148 for Blackwell B300)."""
    try:
        if jax.default_backend() != "gpu":
            return 148
        devices = jax.devices("gpu")
        if devices:
            core_count = getattr(devices[0], "core_count", None)
            if isinstance(core_count, int) and core_count > 0:
                return core_count
            kind = str(getattr(devices[0], "device_kind", "") or "").upper()
            if any(tag in kind for tag in ("B300", "B200", "GB300", "GB200")):
                return 148
            if "H100" in kind or "H200" in kind:
                return 132
            if "A100" in kind:
                return 108
    except Exception:
        pass
    return 148


def _get_persistent_sm_capacity() -> int:
    """Return persistent CTA SM budget matching full GPU SM capacity (148 on B300)."""
    return max(1, _get_num_sms())


def _select_persistent_num_sms(max_total_tiles: int) -> int:
    """Clamp persistent SM capacity to ``max_total_tiles``."""
    return max(1, min(_get_persistent_sm_capacity(), max(1, int(max_total_tiles))))


def _select_fwd_group_size_m(avg_rows: float, num_pid_n: int) -> int:
    """Choose L2 super-group height ``GROUP_SIZE_M`` for persistent forward GEMM."""
    if num_pid_n <= 1:
        return 1
    if avg_rows >= 256.0:
        return 8
    if avg_rows >= 128.0:
        return 4
    return 2


def _round_up_pow2(value: int, options: tuple[int, ...]) -> int:
    """Round *value* up to the smallest allowed power-of-two tile in *options*."""
    v = int(value)
    for opt in options:
        if v <= opt:
            return opt
    return options[-1]


def _select_fwd_tile(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
    block_m: int = 0,
    block_n: int = 0,
    block_k: int = 0,
    *,
    is_gated: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select SM100/WGMMA-safe, SMEM-safe ``(BM, BN, BK, threads, num_stages)`` for forward GMM.

    Uses Blackwell B300-tuned 4-stage TMA defaults for large compute-bound
    workloads and high-occupancy 3-stage decode tiles when ``block_m <= 0`` (or
    ``block_n <= 0`` or ``block_k <= 0``):

    * Large prefill/training (``m >= 1024``, ``avg_rows >= 128``, ``n_out >= 512``):
      - Non-gated: ``BM=128, BN=256, BK=64, threads=256, num_stages=4`` (192 KiB SMEM on SM90/SM100+,
        3 stages / 144 KiB on SM80).
      - Gated (``swiglu``/``geglu``): ``BM=128, BN=128, BK=64, threads=256, num_stages=3`` (144 KiB SMEM).
    * Medium-large prefill (``m >= 512``, ``avg_rows >= 64``):
      - Non-gated ``n_out >= 512``: ``BM=64, BN=256, BK=64, threads=128, num_stages=4`` (160 KiB SMEM on SM90/SM100+).
      - Otherwise: ``BM=64, BN=128, BK=64, threads=128, num_stages=4|3`` (96 KiB / 72 KiB SMEM).
    * Moderate batch (``32 <= avg_rows < 64``):
      ``BM=64, BN=128, BK=64, threads=128, num_stages=3``.
    * Medium-sparse decode (``16 < avg_rows < 32``):
      ``BM=32, BN=128, BK=64, threads=128, num_stages=3``.
    * Low-batch decode (``4 < avg_rows <= 16``):
      ``BM=32, BN=64, BK=64, threads=128, num_stages=3`` (36 KiB SMEM, 6 CTAs/SM).
    * Sparse MoE decode (``avg_rows <= 4``):
      ``BM=16, BN=64, BK=64, threads=128, num_stages=3`` (30 KiB SMEM, 6-7 CTAs/SM;
      ``(16//16)*(64//16) = 4`` warps = 128 threads, exact SM100 MMA match).

    Explicit caller hints are rounded up to legal Tensor-Core powers of two and
    clamped to fit within the active GPU's SMEM budget.
    """
    itemsize = jnp.dtype(dtype).itemsize
    smem_budget = _get_smem_budget_bytes()
    rhs_factor = 2 if is_gated else 1
    bk_opts = (32, 64, 128) if itemsize <= 2 else (16, 32, 64)
    n_out = n // 2 if is_gated else n
    large_stages = 4 if (not is_gated and itemsize <= 2 and smem_budget >= 192 * 1024) else 3

    if block_m > 0 and block_n > 0 and block_k > 0:
        bm = _round_up_pow2(block_m, (16, 32, 64, 128, 256))
        bn = _round_up_pow2(block_n, (64, 128, 256))
        bk = _round_up_pow2(block_k, bk_opts)
        num_stages = large_stages if bm >= 64 else 3
    else:
        avg_rows = m / max(int(num_groups), 1)
        if m <= 2048:
            # Small/medium-M decode (M <= 2048): avoid large BN=256/128 training tiles
            # that under-saturate B300's 148 SMs, and keep BM strictly monotonic in
            # avg_rows (BM=16 for avg_rows <= 4, BM=32 for 4 < avg_rows <= 16) so
            # 512-expert sparse decode (B=16..64) avoids 97-98% wasted BM=64 MMA rows.
            bk = 64 if itemsize <= 2 else 32
            if avg_rows <= 4.0:
                bm, bn, num_stages = 16, 64, 3
            elif avg_rows <= 16.0:
                bm, bn, num_stages = 32, 64, 3
            else:
                bm = 32 if (m <= 256 and avg_rows <= 32.0) else 64
                num_sms = _get_num_sms()
                est_m_tiles = max(1, min(m, max(int(num_groups), (m + bm - 1) // bm)))
                if (
                    not is_gated
                    and itemsize <= 2
                    and est_m_tiles * ((n_out + 127) // 128) >= 2 * num_sms
                    and ((n_out % 128) == 0 or n_out >= 2048)
                ):
                    bn = 128
                    num_stages = large_stages if bm >= 64 else 3
                else:
                    bn = 64
                    num_stages = 3
        elif (
            not is_gated
            and m >= 1024
            and avg_rows >= 128.0
            and n_out >= 512
            and itemsize <= 2
            and smem_budget >= 144 * 1024
        ):
            bm, bn, bk, num_stages = 128, 256, 64, large_stages
        elif m >= 1024 and avg_rows >= 128.0 and n_out >= 128 and itemsize <= 2:
            bm, bn, bk, num_stages = 128, 128, 64, large_stages
        elif (
            not is_gated
            and m >= 512
            and avg_rows >= 64.0
            and n_out >= 512
            and itemsize <= 2
            and smem_budget >= 120 * 1024
        ):
            bm, bn, bk, num_stages = 64, 256, 64, large_stages
        elif m >= 512 and avg_rows >= 64.0 and n_out >= 128 and itemsize <= 2:
            bm, bn, bk, num_stages = 64, 128, 64, large_stages
        elif avg_rows >= 32.0:
            bm, bn, bk, num_stages = 64, 128, 64, 3
        elif avg_rows > 16.0:
            bm, bn, bk, num_stages = 32, 128, 64, 3
        elif avg_rows > 4.0:
            bm = 32
            bn = 64
            bk = 64 if itemsize <= 2 else 32
            num_stages = 3
        else:
            bm = 16
            bn = 64
            bk = 64 if itemsize <= 2 else 32
            num_stages = 3
        if n_out <= 64:
            bn = 64
        if k <= 32:
            bk = bk_opts[0]

    if is_gated and bn > 128:
        bn = 128

    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and num_stages > 2:
        num_stages -= 1
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bk > bk_opts[0]:
        bk //= 2
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bn > 64:
        bn //= 2
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bm > 64:
        bm //= 2

    # SM90/SM100 WGMMA requires >= 64 rows per warp-group (4 warps); only use 256 threads when bm >= 128.
    threads = 256 if (bm >= 128 and bm * bn >= 16384) else 128
    return bm, bn, bk, threads, num_stages


def _select_drhs_tile(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
    *,
    transpose_rhs: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select SM100/WGMMA-safe, SMEM-safe ``(BM_red, BK_out, BN_out, threads, num_stages)`` for ``dRhs``.

    Targets Blackwell B300 persistent multi-stage TMA pipelining (accounting
    for separate ``A_tail``/``B_tail`` SMEM buffers):

    * ``BM=64, BK=128, BN=256, threads=256, num_stages=3`` (192 KiB worst-case
      unmerged including tail buffers) when ``not transpose_rhs`` and
      ``N % 256 == 0`` (Qwen4 / DeepSeek V4 / GLM-5), or mirrored
      ``BK=256, BN=128`` when ``transpose_rhs`` and ``K % 256 == 0`` so
      ``tcgen05`` stays native ``128x256``.
    * ``BM=64, BK=128, BN=128, threads=256, num_stages=4`` (160 KiB worst-case
      unmerged including tail buffers -> 4-stage TMA!) for all other large
      shapes (e.g. Nemotron 3.5 ``K=2688, N=1856``).
    * ``BM=32, BK=64, BN=128|64, threads=128, num_stages=4`` for sparse decode
      (``avg_rows <= 16``), cutting padded tail work in half.
    """
    itemsize = jnp.dtype(dtype).itemsize
    smem_budget = _get_smem_budget_bytes()
    bm_min = 32 if itemsize <= 2 else 16
    min_large_ctas = 2 * _get_num_sms()
    avg_rows = m / max(int(num_groups), 1)
    target_stages = 4 if (itemsize <= 2 and smem_budget >= 160 * 1024) else 3
    if avg_rows >= 64.0 and k >= 128 and n >= 128 and itemsize <= 2:
        if (
            not transpose_rhs
            and (n % 256) == 0
            and smem_budget >= 192 * 1024
            and num_groups * ((k + 127) // 128) * (n // 256) >= min_large_ctas
        ):
            bm, bk, bn, num_stages = 64, 128, 256, target_stages
        elif (
            transpose_rhs
            and (k % 256) == 0
            and smem_budget >= 192 * 1024
            and num_groups * (k // 256) * ((n + 127) // 128) >= min_large_ctas
        ):
            bm, bk, bn, num_stages = 64, 256, 128, target_stages
        else:
            bm, bk, bn, num_stages = 64, 128, 128, target_stages
    elif avg_rows <= 16.0:
        bm, bk, bn, num_stages = bm_min, 64, 128 if n > 64 else 64, target_stages
    else:
        bm, bk, bn, num_stages = 64, 64, 128 if n > 64 else 64, target_stages

    # Account for both pipelined full-tile stages and tail SMEM buffers when M >= BM.
    has_full = m >= bm
    eff_stages = max(1, min(num_stages, m // bm)) if has_full else 1
    stage_mult = (eff_stages + 1) if has_full else 1
    while (bm * bk + bm * bn) * itemsize * stage_mult > smem_budget and num_stages > 2:
        num_stages -= 1
        eff_stages = max(1, min(num_stages, m // bm)) if has_full else 1
        stage_mult = (eff_stages + 1) if has_full else 1
    while (bm * bk + bm * bn) * itemsize * stage_mult > smem_budget and bm > bm_min:
        bm //= 2
        has_full = m >= bm
        eff_stages = max(1, min(num_stages, m // bm)) if has_full else 1
        stage_mult = (eff_stages + 1) if has_full else 1
    while (bm * bk + bm * bn) * itemsize * stage_mult > smem_budget and bn > 64:
        bn //= 2
    while (bm * bk + bm * bn) * itemsize * stage_mult > smem_budget and bk > 64:
        bk //= 2

    out_m = bn if transpose_rhs else bk
    threads = 256 if (out_m >= 128 and bk * bn >= 16384) else 128
    return bm, bk, bn, threads, num_stages


def _get_schedule_ffi(
    m: int,
    num_groups: int,
    group_sizes_len: int,
    group_offset_size: int,
    block_m: int,
    use_group_offset: bool,
):
    """Build (or retrieve from cache) the active-tile schedule FFI callable."""
    key = (
        int(m),
        int(num_groups),
        int(group_sizes_len),
        int(group_offset_size),
        int(block_m),
        bool(use_group_offset),
    )
    with _LOCK:
        cached = _SCHEDULE_CACHE.get(key)
        if cached is not None:
            return cached
        max_tiles = _max_m_tiles(m, block_m, num_groups)
        prim = make_schedule_prim_func(
            m=m,
            num_groups=num_groups,
            group_sizes_len=group_sizes_len,
            group_offset_size=group_offset_size,
            block_m=block_m,
            use_group_offset=use_group_offset,
        )
        out_spec = (
            jax.ShapeDtypeStruct((num_groups,), jnp.int32),
            jax.ShapeDtypeStruct((num_groups,), jnp.int32),
            jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SCHEDULE_CACHE[key] = ffi
        return ffi


def _build_schedule(
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    *,
    m: int,
    num_groups: int,
    block_m: int,
):
    """Run the on-device schedule kernel and return ``(g_starts, g_ends, t_group, t_start, t_count, n_active)``."""
    group_sizes_i32 = group_sizes.astype(jnp.int32)
    group_sizes_len = int(group_sizes_i32.shape[0])
    if group_offset is not None:
        group_offset_i32 = group_offset.reshape((-1,)).astype(jnp.int32)
        if int(group_offset_i32.shape[0]) < 1:
            raise EjkernelRuntimeError("tile-lang grouped_matmul group_offset must contain at least one element.")
        sched_ffi = _get_schedule_ffi(m, num_groups, group_sizes_len, int(group_offset_i32.shape[0]), block_m, True)
        return sched_ffi(group_sizes_i32, group_offset_i32)
    sched_ffi = _get_schedule_ffi(m, num_groups, group_sizes_len, 1, block_m, False)
    return sched_ffi(group_sizes_i32)


def _get_fwd_ffi(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    threads: int,
    num_stages: int,
    transpose_rhs: bool,
    has_existing_out: bool,
    dtype,
    out_dtype,
    existing_dtype,
    fuse_act: str | None = None,
):
    """Build (or retrieve from cache) the active-tile forward GEMM FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    n_out = n // 2 if canonical_act in _GATED_FUSE_ACTS else n
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(block_m),
        int(block_n),
        int(block_k),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        bool(has_existing_out),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(existing_dtype)) if has_existing_out else "",
        canonical_act or "",
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            dtype=dtype,
            out_dtype=out_dtype,
            existing_dtype=existing_dtype if has_existing_out else out_dtype,
            transpose_rhs=transpose_rhs,
            has_existing_out=has_existing_out,
            fuse_act=canonical_act,
            threads=threads,
            num_stages=num_stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, n_out), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_act_fwd_ffi(
    m: int,
    n_pre: int,
    fuse_act: str,
    pre_dtype,
    out_dtype,
    existing_dtype=None,
    *,
    has_existing_out: bool = False,
):
    """Build (or retrieve from cache) the streaming activation forward FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    n_out = n_pre // 2 if canonical_act in _GATED_FUSE_ACTS else n_pre
    key = (
        int(m),
        int(n_pre),
        canonical_act,
        str(jnp.dtype(pre_dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(existing_dtype)) if has_existing_out else "",
        bool(has_existing_out),
    )
    with _LOCK:
        cached = _ACT_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_act_fwd_prim_func(
            m=m,
            n_pre=n_pre,
            fuse_act=canonical_act,
            pre_dtype=pre_dtype,
            out_dtype=out_dtype,
            existing_dtype=existing_dtype if has_existing_out else out_dtype,
            has_existing_out=has_existing_out,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, n_out), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ACT_FWD_CACHE[key] = ffi
        return ffi


def _get_act_bwd_ffi(
    m: int,
    n_pre: int,
    fuse_act: str,
    saved_dtype,
    dout_dtype,
    out_dtype,
    *,
    from_output: bool = False,
):
    """Build (or retrieve from cache) the streaming activation backward FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    key = (
        int(m),
        int(n_pre),
        canonical_act,
        str(jnp.dtype(saved_dtype)),
        str(jnp.dtype(dout_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(from_output),
    )
    with _LOCK:
        cached = _ACT_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_act_bwd_prim_func(
            m=m,
            n_pre=n_pre,
            fuse_act=canonical_act,
            saved_dtype=saved_dtype,
            dout_dtype=dout_dtype,
            out_dtype=out_dtype,
            from_output=from_output,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, n_pre), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ACT_BWD_CACHE[key] = ffi
        return ffi


def _get_fwd_persistent_ffi(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    num_sms: int,
    group_size_m: int,
    threads: int,
    num_stages: int,
    transpose_rhs: bool,
    dtype,
    out_dtype,
    fuse_act: str | None = None,
):
    """Build (or retrieve from cache) the persistent SM-count forward GEMM FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(block_m),
        int(block_n),
        int(block_k),
        int(num_sms),
        int(group_size_m),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
        canonical_act or "",
    )
    with _LOCK:
        cached = _FWD_PERSISTENT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_persistent_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_sms=num_sms,
            dtype=dtype,
            out_dtype=out_dtype,
            transpose_rhs=transpose_rhs,
            fuse_act=canonical_act,
            group_size_m=group_size_m,
            threads=threads,
            num_stages=num_stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, n), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_PERSISTENT_CACHE[key] = ffi
        return ffi


def _get_rhs_bwd(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    transpose_rhs: bool,
    dtype,
    out_dtype=None,
    *,
    block_m: int = 64,
    block_k: int = 64,
    block_n: int = 128,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build (or retrieve from cache) the Tensor-Core RHS backward FFI callable.

    Uses the persistent SM-count kernel (with 16-SM multi-GPU NCCL reservation)
    on large-M compute-bound and high-tile-count workloads, and the grid-launched
    kernel on small shapes.
    """
    resolved_out = dtype if out_dtype is None else out_dtype
    bm = int(block_m)
    bk = int(block_k)
    bn = int(block_n)
    num_pid_k = (int(k) + bk - 1) // bk
    num_pid_n = (int(n) + bn - 1) // bn
    total_tiles = int(num_groups) * num_pid_k * num_pid_n
    sm_cap = _get_persistent_sm_capacity()
    avg_rows = int(m) / max(int(num_groups), 1)
    use_persistent = int(m) >= bm and ((int(m) >= 4096 and avg_rows >= 64.0) or total_tiles >= 2 * sm_cap)
    eff_num_sms = max(1, min(sm_cap, max(1, total_tiles))) if use_persistent else 0
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        bm,
        bk,
        bn,
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(resolved_out)),
        bool(use_persistent),
        int(eff_num_sms),
    )
    with _LOCK:
        cached = _RHS_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        if use_persistent:
            prim = make_rhs_bwd_persistent_prim_func(
                m=m,
                n=n,
                k=k,
                num_groups=num_groups,
                num_sms=eff_num_sms,
                block_m=bm,
                block_k=bk,
                block_n=bn,
                transpose_rhs=transpose_rhs,
                dtype=dtype,
                out_dtype=resolved_out,
                threads=threads,
                num_stages=num_stages,
            )
        else:
            prim = make_rhs_bwd_prim_func(
                m=m,
                n=n,
                k=k,
                num_groups=num_groups,
                block_m=bm,
                block_k=bk,
                block_n=bn,
                transpose_rhs=transpose_rhs,
                dtype=dtype,
                out_dtype=resolved_out,
                threads=threads,
                num_stages=num_stages,
            )
        r1 = n if transpose_rhs else k
        r2 = k if transpose_rhs else n
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, r1, r2), jnp.dtype(resolved_out)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RHS_BWD_CACHE[key] = ffi
        return ffi


def _validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    transpose_rhs: bool,
    fuse_act: str | None = None,
) -> tuple[int, int, int, int]:
    """Validate shapes and availability of TileLang FFI, returning ``(m, n_rhs, k, num_groups)``."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("grouped_matmul_tilelang requires tilelang + jax_tvm_ffi.")
    if lhs.ndim != 2 or rhs.ndim != 3:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmul expects lhs rank 2 and rhs rank 3, got {lhs.shape=} {rhs.shape=}."
        )
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    if m <= 0 or k <= 0 or n <= 0 or num_groups <= 0:
        raise EjkernelRuntimeError(f"tile-lang grouped_matmul requires positive dims, got {(m, n, k, num_groups)=}.")
    if transpose_rhs:
        if int(rhs.shape[2]) != k:
            raise EjkernelRuntimeError(f"transposed rhs must have shape (groups, n, {k}), got {rhs.shape}.")
    elif int(rhs.shape[1]) != k:
        raise EjkernelRuntimeError(f"rhs must have shape (groups, {k}, n), got {rhs.shape}.")
    if group_offset is None and int(group_sizes.shape[0]) != num_groups:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmul group_sizes length must match rhs groups {num_groups}, got {group_sizes.shape}."
        )
    canonical_act = _normalize_fuse_act(fuse_act)
    is_gated = canonical_act in _GATED_FUSE_ACTS
    if is_gated and (n % 2) != 0:
        raise EjkernelRuntimeError(f"Gated fuse_act={canonical_act!r} requires even rhs width, got {n}.")
    n_out = n // 2 if is_gated else n
    if existing_out is not None and tuple(existing_out.shape) != (m, n_out):
        raise EjkernelRuntimeError(f"existing_out must have shape ({m}, {n_out}), got {existing_out.shape}.")
    return m, n, k, num_groups


def _run_fwd_with_schedule(
    lhs: jax.Array,
    rhs: jax.Array,
    tile_group: jax.Array,
    tile_row_start: jax.Array,
    tile_row_count: jax.Array,
    existing_out: jax.Array | None,
    *,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    block_m: int,
    block_n: int,
    block_k: int,
    threads: int,
    num_stages: int,
    fuse_act: str | None = None,
    group_ends: jax.Array | None = None,
    num_active_tiles: jax.Array | None = None,
) -> jax.Array:
    """Execute the persistent or active-tile forward GEMM using a prebuilt tile schedule."""
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    rhs_cast = rhs if rhs.dtype == lhs.dtype else rhs.astype(lhs.dtype)
    has_existing = existing_out is not None
    canonical_act = _normalize_fuse_act(fuse_act)
    is_gated = canonical_act in _GATED_FUSE_ACTS
    avg_rows = m / max(num_groups, 1)

    if (
        group_ends is not None
        and num_active_tiles is not None
        and not has_existing
        and not is_gated
        and m >= 4096
        and avg_rows >= 64.0
    ):
        num_pid_n = (n + int(block_n) - 1) // int(block_n)
        max_tiles = _max_m_tiles(m, int(block_m), num_groups)
        eff_num_sms = _select_persistent_num_sms(max_tiles * num_pid_n)
        group_size_m = _select_fwd_group_size_m(avg_rows, num_pid_n)
        ffi = _get_fwd_persistent_ffi(
            m,
            n,
            k,
            num_groups,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_sms=eff_num_sms,
            group_size_m=group_size_m,
            threads=threads,
            num_stages=num_stages,
            transpose_rhs=transpose_rhs,
            dtype=lhs.dtype,
            out_dtype=out_dtype,
            fuse_act=canonical_act,
        )
        return ffi(lhs, rhs_cast, group_ends, tile_group, tile_row_start, tile_row_count, num_active_tiles)

    ffi = _get_fwd_ffi(
        m,
        n,
        k,
        num_groups,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        threads=threads,
        num_stages=num_stages,
        transpose_rhs=transpose_rhs,
        has_existing_out=has_existing,
        dtype=lhs.dtype,
        out_dtype=out_dtype,
        existing_dtype=existing_out.dtype if has_existing else out_dtype,
        fuse_act=canonical_act,
    )
    if has_existing:
        return ffi(lhs, rhs_cast, tile_group, tile_row_start, tile_row_count, existing_out)
    return ffi(lhs, rhs_cast, tile_group, tile_row_start, tile_row_count)


def grouped_matmul_tilelang(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type=None,
    group_offset: jax.Array | None = None,
    existing_out: jax.Array | None = None,
    transpose_rhs: bool = False,
    block_m: int = 0,
    block_n: int = 0,
    block_k: int = 0,
    fuse_act: str | None = None,
) -> jax.Array:
    """Forward-only active-tile grouped matmul: ``out[g_rows] = act(lhs[g_rows] @ rhs[g])``.

    Args:
        lhs: ``(m, k)`` input matrix.
        rhs: ``(num_groups, k, n)`` weight tensor - or ``(num_groups, n, k)``
            when ``transpose_rhs=True``.
        group_sizes: ``(num_groups,)`` or ``(num_shards,)`` int32 row counts.
        preferred_element_type: Output dtype (defaults to ``lhs.dtype``).
        group_offset: Optional shard starting offset into ``group_sizes``.
        existing_out: Optional ``(m, out_n)`` tensor to accumulate into.
        transpose_rhs: If True, ``rhs`` is stored in ``(G, n, k)`` layout.
        block_m: Optional tile height hint (``<= 0`` selects Blackwell default).
        block_n: Optional tile width hint (``<= 0`` selects Blackwell default).
        block_k: Optional tile depth hint (``<= 0`` selects Blackwell default).
        fuse_act: Optional fused activation epilogue: ``None``, ``"relu2"``,
            ``"silu"``, ``"gelu"``, ``"swiglu"``, or ``"geglu"``.

    Returns:
        ``(m, out_n)`` output array in ``preferred_element_type`` (or ``lhs.dtype``).
    """
    canonical_act = _normalize_fuse_act(fuse_act)
    is_gated = canonical_act in _GATED_FUSE_ACTS
    m, n, k, num_groups = _validate_inputs(
        lhs, rhs, group_sizes, group_offset, existing_out, transpose_rhs, fuse_act=canonical_act
    )
    out_dtype = lhs.dtype if preferred_element_type is None else jnp.dtype(preferred_element_type)
    bm, bn, bk, threads, num_stages = _select_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
        is_gated=is_gated,
    )
    _, group_ends, tile_group, tile_row_start, tile_row_count, num_active_tiles = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )
    return _run_fwd_with_schedule(
        lhs,
        rhs,
        tile_group,
        tile_row_start,
        tile_row_count,
        existing_out,
        transpose_rhs=bool(transpose_rhs),
        out_dtype=out_dtype,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        threads=threads,
        num_stages=num_stages,
        fuse_act=canonical_act,
        group_ends=group_ends,
        num_active_tiles=num_active_tiles,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11))
def _grouped_matmul_core(
    lhs,
    rhs,
    group_sizes,
    group_offset,
    existing_out,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
    fuse_act: str | None,
):
    _ = existing_out_dtype
    return grouped_matmul_tilelang(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=out_dtype,
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=transpose_rhs,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        fuse_act=fuse_act,
    )


def _grouped_matmul_fwd(
    lhs,
    rhs,
    group_sizes,
    group_offset,
    existing_out,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
    fuse_act: str | None,
):
    m, n, k, num_groups = _validate_inputs(
        lhs, rhs, group_sizes, group_offset, existing_out, transpose_rhs, fuse_act=fuse_act
    )
    bm, bn, bk, threads, num_stages = _select_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
        is_gated=False,
    )
    group_starts, group_ends, tile_group, tile_row_start, tile_row_count, num_active_tiles = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )

    if fuse_act is None:
        out = _run_fwd_with_schedule(
            lhs,
            rhs,
            tile_group,
            tile_row_start,
            tile_row_count,
            existing_out,
            transpose_rhs=bool(transpose_rhs),
            out_dtype=out_dtype,
            block_m=bm,
            block_n=bn,
            block_k=bk,
            threads=threads,
            num_stages=num_stages,
            fuse_act=None,
            group_ends=group_ends,
            num_active_tiles=num_active_tiles,
        )
        saved_act = None
    elif fuse_act == "relu2" and existing_out_dtype is None:
        # Zero-extra-HBM relu2 backward: save output y = relu(x)^2 and recover
        # d/dx = 2 * sqrt(max(y, 0)) without allocating pre-activation storage.
        out = _run_fwd_with_schedule(
            lhs,
            rhs,
            tile_group,
            tile_row_start,
            tile_row_count,
            None,
            transpose_rhs=bool(transpose_rhs),
            out_dtype=out_dtype,
            block_m=bm,
            block_n=bn,
            block_k=bk,
            threads=threads,
            num_stages=num_stages,
            fuse_act="relu2",
            group_ends=group_ends,
            num_active_tiles=num_active_tiles,
        )
        saved_act = out
    else:
        pre = _run_fwd_with_schedule(
            lhs,
            rhs,
            tile_group,
            tile_row_start,
            tile_row_count,
            None,
            transpose_rhs=bool(transpose_rhs),
            out_dtype=lhs.dtype,
            block_m=bm,
            block_n=bn,
            block_k=bk,
            threads=threads,
            num_stages=num_stages,
            fuse_act=None,
            group_ends=group_ends,
            num_active_tiles=num_active_tiles,
        )
        act_fwd_ffi = _get_act_fwd_ffi(
            m,
            n,
            fuse_act,
            lhs.dtype,
            out_dtype,
            existing_dtype=existing_out.dtype if existing_out is not None else out_dtype,
            has_existing_out=existing_out is not None,
        )
        out = act_fwd_ffi(pre, existing_out) if existing_out is not None else act_fwd_ffi(pre)
        saved_act = pre

    # Save compact schedule buffers and avoid retaining existing_out in residuals.
    return out, (
        lhs,
        rhs,
        group_sizes,
        group_offset,
        group_starts,
        group_ends,
        tile_group,
        tile_row_start,
        tile_row_count,
        num_active_tiles,
        saved_act,
    )


def _grouped_matmul_bwd(
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
    fuse_act: str | None,
    residual,
    grad,
):
    _ = out_dtype
    (
        lhs,
        rhs,
        group_sizes,
        group_offset,
        group_starts,
        group_ends,
        tile_group,
        tile_row_start,
        tile_row_count,
        num_active_tiles,
        saved_act,
    ) = residual
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])

    if fuse_act is None:
        grad_lhs_dtype = grad if grad.dtype == lhs.dtype else grad.astype(lhs.dtype)
    elif fuse_act == "relu2" and existing_out_dtype is None:
        act_bwd_ffi = _get_act_bwd_ffi(
            m,
            n,
            "relu2",
            saved_act.dtype,
            grad.dtype,
            lhs.dtype,
            from_output=True,
        )
        grad_lhs_dtype = act_bwd_ffi(saved_act, grad)
    else:
        act_bwd_ffi = _get_act_bwd_ffi(
            m,
            n,
            fuse_act,
            saved_act.dtype,
            grad.dtype,
            lhs.dtype,
            from_output=False,
        )
        grad_lhs_dtype = act_bwd_ffi(saved_act, grad)

    # Re-derive the static forward BM deterministically (never store Python ints in VJP residuals).
    fwd_bm, _, _, _, _ = _select_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
        is_gated=False,
    )

    avg_rows = m / max(num_groups, 1)
    if fwd_bm >= 64 and avg_rows >= 64.0 and k >= 512 and jnp.dtype(lhs.dtype).itemsize <= 2:
        dlhs_bn_hint = 256
    elif avg_rows <= 16.0:
        dlhs_bn_hint = 64
    else:
        dlhs_bn_hint = 128 if k > 64 else 64

    # dLhs reuses the persistent/active-tile forward kernel and saved tile table when BM matches.
    dlhs_bm, dlhs_bn, dlhs_bk, dlhs_threads, dlhs_stages = _select_fwd_tile(
        m,
        k,
        n,
        num_groups,
        lhs.dtype,
        block_m=fwd_bm,
        block_n=dlhs_bn_hint,
        block_k=64 if n > 32 else 32,
        is_gated=False,
    )
    if dlhs_bm == fwd_bm:
        dlhs_ge, dlhs_tg, dlhs_trs, dlhs_trc, dlhs_nat = (
            group_ends,
            tile_group,
            tile_row_start,
            tile_row_count,
            num_active_tiles,
        )
    else:
        _, dlhs_ge, dlhs_tg, dlhs_trs, dlhs_trc, dlhs_nat = _build_schedule(
            group_sizes,
            group_offset,
            m=m,
            num_groups=num_groups,
            block_m=dlhs_bm,
        )
    dlhs = _run_fwd_with_schedule(
        grad_lhs_dtype,
        rhs,
        dlhs_tg,
        dlhs_trs,
        dlhs_trc,
        None,
        transpose_rhs=not bool(transpose_rhs),
        out_dtype=lhs.dtype,
        block_m=dlhs_bm,
        block_n=dlhs_bn,
        block_k=dlhs_bk,
        threads=dlhs_threads,
        num_stages=dlhs_stages,
        fuse_act=None,
        group_ends=dlhs_ge,
        num_active_tiles=dlhs_nat,
    )

    # dRhs uses the dedicated Tensor-Core backward kernel with saved GroupStarts/GroupEnds.
    drhs_bm, drhs_bk, drhs_bn, drhs_threads, drhs_stages = _select_drhs_tile(
        m, n, k, num_groups, lhs.dtype, transpose_rhs=bool(transpose_rhs)
    )
    drhs = _get_rhs_bwd(
        m,
        n,
        k,
        num_groups,
        bool(transpose_rhs),
        lhs.dtype,
        out_dtype=rhs.dtype,
        block_m=drhs_bm,
        block_k=drhs_bk,
        block_n=drhs_bn,
        threads=drhs_threads,
        num_stages=drhs_stages,
    )(lhs, grad_lhs_dtype, group_starts, group_ends)

    dexisting = grad.astype(existing_out_dtype) if existing_out_dtype is not None else None
    return dlhs, drhs, None, None, dexisting


_grouped_matmul_core.defvjp(_grouped_matmul_fwd, _grouped_matmul_bwd)


def grouped_matmul_trainable_tilelang(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type=None,
    group_offset: jax.Array | None = None,
    existing_out: jax.Array | None = None,
    transpose_rhs: bool = False,
    block_m: int = 0,
    block_n: int = 0,
    block_k: int = 0,
    fuse_act: str | None = None,
) -> jax.Array:
    """Differentiable active-tile grouped matmul with native Tensor-Core VJP.

    Supports ``lhs``, ``rhs``, and ``existing_out`` gradients, optional 0-D or
    1-D ``group_offset``, both ``transpose_rhs=False`` and ``True``, optional
    ``fuse_act`` (``"relu2"``, ``"silu"``, ``"gelu"``, ``"swiglu"``,
    ``"geglu"``), and ``preferred_element_type`` in
    ``{float16, bfloat16, float32}``.
    """
    canonical_act = _normalize_fuse_act(fuse_act)
    out_dtype = lhs.dtype if preferred_element_type is None else jnp.dtype(preferred_element_type)
    existing_out_dtype = jnp.dtype(existing_out.dtype) if existing_out is not None else None
    return _grouped_matmul_core(
        lhs,
        rhs,
        group_sizes,
        group_offset,
        existing_out,
        bool(transpose_rhs),
        out_dtype,
        existing_out_dtype,
        int(block_m),
        int(block_n),
        int(block_k),
        canonical_act,
    )


__all__ = [
    "_SMEM_BUDGET_BYTES",
    "_build_schedule",
    "_get_compute_capability",
    "_get_fwd_ffi",
    "_get_fwd_persistent_ffi",
    "_get_num_sms",
    "_get_persistent_sm_capacity",
    "_get_rhs_bwd",
    "_get_schedule_ffi",
    "_get_smem_budget_bytes",
    "_normalize_fuse_act",
    "_run_fwd_with_schedule",
    "_select_drhs_tile",
    "_select_fwd_group_size_m",
    "_select_fwd_tile",
    "_select_persistent_num_sms",
    "grouped_matmul_tilelang",
    "grouped_matmul_trainable_tilelang",
]
