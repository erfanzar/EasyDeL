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

"""Blackwell SM100+ TMEM/tcgen05 dispatch & JAX custom_vjp glue for grouped matmul.

Routes Blackwell (``100 <= cc <= 110``, e.g. B200/GB200/B300) BF16/FP16
compute-bound grouped GEMM forward, ``dlhs``, and ``drhs`` calls to the
``T.alloc_tmem`` + ``tcgen05.mma`` pure-TMA kernels in :mod:`._kernel`, while
delegating non-SM100 GPUs (Hopper/Ampere/Ada/SM120), ``float32`` inputs,
sparse small-M decode, and non-TMA-aligned dimensions to the shared legacy
active-tile kernels in :mod:`.._grouped_matmul_impl`.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call

from .._grouped_matmul_impl import (
    _DEFAULT_COMPILE_FLAGS,
    _build_schedule,
    _get_act_bwd_ffi,
    _get_act_fwd_ffi,
    _get_compute_capability,
    _get_smem_budget_bytes,
    _normalize_fuse_act,
    _round_up_pow2,
    _validate_inputs,
)
from .._grouped_matmul_impl import (
    _get_rhs_bwd as _legacy_get_rhs_bwd,
)
from .._grouped_matmul_impl import (
    _run_fwd_with_schedule as _legacy_run_fwd_with_schedule,
)
from .._grouped_matmul_impl import (
    _select_drhs_tile as _legacy_select_drhs_tile,
)
from .._grouped_matmul_impl import (
    _select_fwd_tile as _legacy_select_fwd_tile,
)
from .._grouped_matmul_impl import (
    grouped_matmul_tilelang as _legacy_grouped_matmul_tilelang,
)
from .._grouped_matmul_kernel import _GATED_FUSE_ACTS, _max_m_tiles
from ._kernel import (
    make_fwd_dual_gated_sm100_tmem_prim_func,
    make_fwd_sm100_tmem_prim_func,
    make_rhs_bwd_sm100_tail_prim_func,
    make_rhs_bwd_sm100_tmem_prim_func,
)

_SM100_TMEM_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)})
_MAX_CUDA_GRID_Y = 65535
_INT32_ELEM_LIMIT = 2_000_000_000
_NO_WS_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}

_SM100_FWD_CACHE: dict[tuple, callable] = {}
_SM100_DUAL_GATED_FWD_CACHE: dict[tuple, callable] = {}
_SM100_RHS_BWD_CACHE: dict[tuple, callable] = {}
_SM100_RHS_BWD_TAIL_CACHE: dict[tuple, callable] = {}
_SM100_LOCK = threading.Lock()


def _is_sm100_blackwell() -> bool:
    """Return ``True`` when running on an NVIDIA Blackwell SM100-SM110 GPU (``tcgen05`` + TMEM)."""
    cc = _get_compute_capability()
    return cc is not None and 100 <= cc <= 110


def _can_use_sm100_tmem_fwd(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
    *,
    is_gated: bool = False,
    block_m: int = 0,
) -> bool:
    """Return ``True`` if forward/``dlhs`` qualifies for Blackwell SM100 TMEM + ``tcgen05``.

    Checks:
        * Active GPU compute capability is in ``[100, 110]`` (matching TileLang
          0.1.9's ``TargetIsSm100``).
        * Operand dtype is ``bfloat16`` or ``float16`` (2-byte TMA & ``tcgen05``).
        * ``K >= 16`` and ``K % 16 == 0`` (``GetTCGEN5MMAMeta`` ``atom_k=16`` and
          32-byte TMA stride alignment on ``Lhs`` / transposed ``Rhs``).
        * ``N_out % 8 == 0`` (16-byte TMA stride and gated up-slice alignment).
        * Sufficient row density (``m >= 128`` and ``avg_rows >= 32.0``, or
          explicit ``block_m >= 64`` with ``m >= 64``) so top-level constant-K
          ``T.Pipelined`` does not waste CTAs on sparse small-M decode.
        * Grid Y (``MAX_TILES``) fits within CUDA's 65,535 ``gridDim.y`` limit.
    """
    if not _is_sm100_blackwell():
        return False
    if jnp.dtype(dtype) not in _SM100_TMEM_DTYPES:
        return False
    if int(k) < 16 or (int(k) % 16) != 0:
        return False
    if is_gated and (int(n) % 2) != 0:
        return False
    n_out = int(n) // 2 if is_gated else int(n)
    if n_out < 8 or (n_out % 8) != 0:
        return False
    avg_rows = int(m) / max(int(num_groups), 1)
    if int(block_m) >= 64:
        if int(m) < 64:
            return False
    elif int(m) < 128 or avg_rows < 32.0:
        return False
    min_bm = 128 if (int(block_m) >= 128 or (int(block_m) <= 0 and int(m) >= 1024 and avg_rows >= 96.0)) else 64
    return _max_m_tiles(int(m), min_bm, int(num_groups)) <= _MAX_CUDA_GRID_Y


def can_use_sm100_dual_gated_fwd(
    m: int,
    n_out: int,
    k: int,
    num_groups: int,
    dtype,
    *,
    block_m: int = 0,
) -> bool:
    """Return ``True`` if separate ``(rhs_gate, rhs_up)`` gated GEMM qualifies for SM100 dual-TMEM."""
    if (int(num_groups) * int(k) * int(n_out)) >= _INT32_ELEM_LIMIT:
        return False
    return _can_use_sm100_tmem_fwd(
        m,
        int(n_out) * 2,
        k,
        num_groups,
        dtype,
        is_gated=True,
        block_m=block_m,
    )


def _can_use_sm100_tmem_drhs(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
) -> bool:
    """Return ``True`` if ``drhs`` qualifies for Blackwell SM100 TMEM + ``tcgen05``."""
    if not _is_sm100_blackwell():
        return False
    if jnp.dtype(dtype) not in _SM100_TMEM_DTYPES:
        return False
    if int(m) < 64 or int(k) < 16 or int(n) < 16:
        return False
    if (int(k) % 8) != 0 or (int(n) % 8) != 0:
        return False
    avg_rows = int(m) / max(int(num_groups), 1)
    if avg_rows < 32.0:
        return False
    if int(num_groups) > _MAX_CUDA_GRID_Y:
        return False
    return ((int(k) + 63) // 64) <= _MAX_CUDA_GRID_Y


def _select_sm100_fwd_tile(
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
    """Select SM100 TMEM + ``tcgen05`` ``(BM, BN, BK, threads, num_stages)`` for forward/``dlhs``.

    All selected tiles satisfy TileLang 0.1.9 ``GetTCGEN5MMAMeta`` constraints
    (``BM in {64, 128}``, ``BN in {64, 128, 256}``, ``BK in {32, 64, 128}``),
    fit within the active GPU's SMEM budget (<= 208 KiB on B300 including
    ``C_shared`` / ``G_shared`` epilogue staging, leaving 20 KiB headroom),
    keep TMEM columns ``<= 256`` (50% of 512), and use ``threads=128``
    (``__launch_bounds__(256, 1)`` with TileLang's 128-thread TMA warpgroup).
    Gated (SwiGLU/GeGLU) forward uses ``128x128x64 stg=3`` (144 KiB pipeline +
    64 KiB FP32 ``G_shared`` = 208 KiB) for 3-stage TMA overlap and zero spills.
    """
    itemsize = jnp.dtype(dtype).itemsize
    smem_budget = max(_get_smem_budget_bytes(), 208 * 1024)
    rhs_factor = 2 if is_gated else 1
    n_out = int(n) // 2 if is_gated else int(n)
    avg_rows = int(m) / max(int(num_groups), 1)

    if int(block_m) > 0:
        bm = _round_up_pow2(block_m, (64, 128))
    elif int(m) >= 1024 and avg_rows >= 96.0:
        bm = 128
    else:
        bm = 64

    bn_opts = (64, 128) if is_gated else (64, 128, 256)
    if int(block_n) > 0:
        bn = _round_up_pow2(block_n, bn_opts)
    elif not is_gated and (n_out >= 192 or (n_out % 256) == 0):
        bn = 256
    elif n_out >= 128:
        bn = 128
    else:
        bn = 64

    if int(block_k) > 0:
        bk = _round_up_pow2(block_k, (32, 64, 128))
    else:
        bk = 32 if int(k) <= 32 else 64

    num_stages = 3 if is_gated else 4

    def _fwd_smem_bytes(cur_bm: int, cur_bn: int, cur_bk: int, cur_stages: int) -> int:
        pipe_bytes = (cur_bm * cur_bk + rhs_factor * cur_bk * cur_bn) * itemsize * cur_stages
        epilogue_bytes = (cur_bm * cur_bn * 4) if is_gated else (cur_bm * 128)
        return pipe_bytes + epilogue_bytes

    while _fwd_smem_bytes(bm, bn, bk, num_stages) > smem_budget and num_stages > 2:
        num_stages -= 1
    while _fwd_smem_bytes(bm, bn, bk, num_stages) > smem_budget and bk > 32:
        bk //= 2
    while _fwd_smem_bytes(bm, bn, bk, num_stages) > smem_budget and bn > 64:
        bn //= 2
    while _fwd_smem_bytes(bm, bn, bk, num_stages) > smem_budget and bm > 64:
        bm //= 2

    threads = 128
    return bm, bn, bk, threads, num_stages


def _select_sm100_drhs_tile(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
    *,
    transpose_rhs: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select SM100 TMEM + ``tcgen05`` ``(BM_red, BK_out, BN_out, threads, num_stages)`` for ``drhs``.

    Targets native ``128x256x64`` ``tcgen05.mma`` (``BM=64, BK=128, BN=256`` for
    standard ``(G, K, N)`` or mirrored ``BM=64, BK=256, BN=128`` for transposed
    ``(G, N, K)``) with 3-stage pure-TMA pipelining (144 KiB pipelined + 48 KiB
    native ``tcgen05`` tail inputs + 16 KiB ``C_shared`` TMA store staging =
    208 KiB, leaving 20 KiB headroom within B300's 228 KiB SMEM) and 128
    consumer threads (``__launch_bounds__(256, 1)``) whenever ``N >= 192`` and
    ``K >= 128`` (swapped for ``transpose_rhs=True``).
    """
    _ = num_groups
    itemsize = jnp.dtype(dtype).itemsize
    # SM100/SM103 expose 228 KiB SMEM per SM; 208 KiB leaves 20 KiB headroom
    # for mbarriers and ProducerConsumerWarpSpecialized state.
    smem_budget = max(_get_smem_budget_bytes(), 208 * 1024)
    bm = 64 if int(m) >= 64 else 32

    if transpose_rhs:
        if int(n) >= 128 and int(k) >= 192 and smem_budget >= 208 * 1024:
            bn, bk, num_stages = 128, 256, 4
        elif int(n) >= 128 and int(k) >= 128:
            bn, bk, num_stages = 128, 128, 4
        else:
            bn = 128 if int(n) >= 128 else 64
            bk = 128 if int(k) >= 128 else 64
            num_stages = 4
    else:
        if int(k) >= 128 and int(n) >= 192 and smem_budget >= 208 * 1024:
            bk, bn, num_stages = 128, 256, 4
        elif int(k) >= 128 and int(n) >= 128:
            bk, bn, num_stages = 128, 128, 4
        else:
            bk = 128 if int(k) >= 128 else 64
            bn = 128 if int(n) >= 128 else 64
            num_stages = 4

    def _drhs_smem_bytes(cur_bm: int, cur_bk: int, cur_bn: int, cur_stages: int) -> int:
        has_full = int(m) >= cur_bm
        eff_stages = max(1, min(cur_stages, int(m) // cur_bm)) if has_full else 1
        out_m = cur_bn if transpose_rhs else cur_bk
        pipe_bytes = (cur_bm * cur_bk + cur_bm * cur_bn) * itemsize * eff_stages
        c_sh_bytes = out_m * 128
        return (pipe_bytes + c_sh_bytes) if has_full else ((cur_bm * cur_bk + cur_bm * cur_bn) * itemsize)

    while _drhs_smem_bytes(bm, bk, bn, num_stages) > smem_budget and num_stages > 2:
        num_stages -= 1
    while _drhs_smem_bytes(bm, bk, bn, num_stages) > smem_budget and bm > 32:
        bm //= 2
    while _drhs_smem_bytes(bm, bk, bn, num_stages) > smem_budget and bn > 64:
        bn //= 2
    while _drhs_smem_bytes(bm, bk, bn, num_stages) > smem_budget and bk > 64:
        bk //= 2

    threads = 128
    return bm, bk, bn, threads, num_stages


def _get_fwd_sm100_ffi(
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
    """Build (or retrieve from cache) the SM100 TMEM forward/``dlhs`` FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    n_out = int(n) // 2 if canonical_act in _GATED_FUSE_ACTS else int(n)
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
    with _SM100_LOCK:
        cached = _SM100_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_sm100_tmem_prim_func(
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
        _SM100_FWD_CACHE[key] = ffi
        return ffi


def _get_dual_gated_fwd_sm100_ffi(
    m: int,
    n_out: int,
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
    fuse_act: str,
):
    """Build (or retrieve from cache) the SM100 dual-TMEM separate-gate/up FFI callable."""
    canonical_act = _normalize_fuse_act(fuse_act)
    key = (
        int(m),
        int(n_out),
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
    with _SM100_LOCK:
        cached = _SM100_DUAL_GATED_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_dual_gated_sm100_tmem_prim_func(
            m=m,
            n_out=n_out,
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
            output_shape_dtype=jax.ShapeDtypeStruct((m, int(n_out)), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SM100_DUAL_GATED_FWD_CACHE[key] = ffi
        return ffi


def _get_rhs_bwd_sm100_ffi(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    transpose_rhs: bool,
    dtype,
    out_dtype=None,
    *,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 256,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build (or retrieve from cache) the SM100 TMEM ``drhs`` FFI callable."""
    resolved_out = dtype if out_dtype is None else out_dtype
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(block_m),
        int(block_k),
        int(block_n),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(resolved_out)),
    )
    with _SM100_LOCK:
        cached = _SM100_RHS_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_rhs_bwd_sm100_tmem_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            block_m=block_m,
            block_k=block_k,
            block_n=block_n,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            out_dtype=resolved_out,
            threads=threads,
            num_stages=num_stages,
        )
        r1 = int(n) if transpose_rhs else int(k)
        r2 = int(k) if transpose_rhs else int(n)
        use_no_ws = int(m) < int(block_m)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, r1, r2), jnp.dtype(resolved_out)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_NO_WS_PASS_CONFIGS if use_no_ws else None,
        )
        _SM100_RHS_BWD_CACHE[key] = ffi
        return ffi


def _get_rhs_bwd_sm100_tail_ffi(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    transpose_rhs: bool,
    dtype,
    out_dtype=None,
    *,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 256,
    threads: int = 128,
):
    """Build (or retrieve from cache) the SM100 TMEM in-place partial-tail ``drhs`` FFI callable."""
    resolved_out = dtype if out_dtype is None else out_dtype
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(block_m),
        int(block_k),
        int(block_n),
        int(threads),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(resolved_out)),
    )
    with _SM100_LOCK:
        cached = _SM100_RHS_BWD_TAIL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_rhs_bwd_sm100_tail_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            block_m=block_m,
            block_k=block_k,
            block_n=block_n,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            out_dtype=resolved_out,
            threads=threads,
        )
        r1 = int(n) if transpose_rhs else int(k)
        r2 = int(k) if transpose_rhs else int(n)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, r1, r2), jnp.dtype(resolved_out)),
            input_output_aliases={4: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_NO_WS_PASS_CONFIGS,
        )
        _SM100_RHS_BWD_TAIL_CACHE[key] = ffi
        return ffi


def _run_fwd_sm100_with_schedule(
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
) -> jax.Array:
    """Execute the Blackwell SM100 TMEM + ``tcgen05`` forward GEMM using a prebuilt schedule."""
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    rhs_cast = rhs if rhs.dtype == lhs.dtype else rhs.astype(lhs.dtype)
    has_existing = existing_out is not None
    ffi = _get_fwd_sm100_ffi(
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
        fuse_act=fuse_act,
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
    """Forward-only grouped matmul using Blackwell SM100 TMEM + ``tcgen05`` when eligible.

    Falls back automatically to :func:`.._grouped_matmul_impl.grouped_matmul_tilelang`
    on pre-Blackwell GPUs, ``float32`` inputs, sparse decode, or non-TMA-aligned shapes.
    """
    canonical_act = _normalize_fuse_act(fuse_act)
    is_gated = canonical_act in _GATED_FUSE_ACTS
    m, n, k, num_groups = _validate_inputs(
        lhs, rhs, group_sizes, group_offset, existing_out, transpose_rhs, fuse_act=canonical_act
    )
    if not _can_use_sm100_tmem_fwd(m, n, k, num_groups, lhs.dtype, is_gated=is_gated, block_m=int(block_m)):
        return _legacy_grouped_matmul_tilelang(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=preferred_element_type,
            group_offset=group_offset,
            existing_out=existing_out,
            transpose_rhs=transpose_rhs,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            fuse_act=canonical_act,
        )

    out_dtype = lhs.dtype if preferred_element_type is None else jnp.dtype(preferred_element_type)
    bm, bn, bk, threads, num_stages = _select_sm100_fwd_tile(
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
    _, _, tile_group, tile_row_start, tile_row_count, _ = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )
    return _run_fwd_sm100_with_schedule(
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
    )


def grouped_matmul_dual_gated_tilelang(
    lhs: jax.Array,
    rhs_gate: jax.Array,
    rhs_up: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type=None,
    group_offset: jax.Array | None = None,
    existing_out: jax.Array | None = None,
    transpose_rhs: bool = False,
    block_m: int = 0,
    block_n: int = 0,
    block_k: int = 0,
    fuse_act: str = "swiglu",
    act_limit: float | None = None,
) -> jax.Array:
    """Execute Blackwell SM100 dual-TMEM fused gated grouped matmul on separate ``(rhs_gate, rhs_up)``.

    Reads ``lhs`` once and streams ``rhs_gate [G, K, N_out]`` and
    ``rhs_up [G, K, N_out]`` via pure 3D TMA into dual TMEM accumulators
    without concatenating weights in HBM.
    """
    act_spec = (
        f"clamped_swiglu:{float(act_limit)!r}"
        if str(fuse_act).strip().lower() == "clamped_swiglu" and act_limit is not None
        else str(fuse_act)
    )
    canonical_act = _normalize_fuse_act(act_spec)
    if canonical_act not in _GATED_FUSE_ACTS:
        raise ValueError(f"grouped_matmul_dual_gated_tilelang requires a gated fuse_act, got {fuse_act!r}.")
    if tuple(rhs_gate.shape) != tuple(rhs_up.shape):
        raise ValueError(f"rhs_gate and rhs_up must match shape, got {rhs_gate.shape} vs {rhs_up.shape}.")
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs_gate.shape[0])
    n_out = int(rhs_gate.shape[1] if transpose_rhs else rhs_gate.shape[2])
    out_dtype = lhs.dtype if preferred_element_type is None else jnp.dtype(preferred_element_type)
    if not can_use_sm100_dual_gated_fwd(m, n_out, k, num_groups, lhs.dtype, block_m=int(block_m)):
        raise ValueError(
            "Shape/device does not qualify for SM100 dual-TMEM grouped_matmul "
            f"(m={m}, k={k}, n_out={n_out}, g={num_groups}, dtype={lhs.dtype})."
        )
    bm, bn, bk, threads, num_stages = _select_sm100_fwd_tile(
        m,
        n_out * 2,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
        is_gated=True,
    )
    _, _, tile_group, tile_row_start, tile_row_count, _ = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )
    rg_cast = rhs_gate if rhs_gate.dtype == lhs.dtype else rhs_gate.astype(lhs.dtype)
    ru_cast = rhs_up if rhs_up.dtype == lhs.dtype else rhs_up.astype(lhs.dtype)
    has_existing = existing_out is not None
    ffi = _get_dual_gated_fwd_sm100_ffi(
        m,
        n_out,
        k,
        num_groups,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        threads=threads,
        num_stages=num_stages,
        transpose_rhs=bool(transpose_rhs),
        has_existing_out=has_existing,
        dtype=lhs.dtype,
        out_dtype=out_dtype,
        existing_dtype=existing_out.dtype if has_existing else out_dtype,
        fuse_act=canonical_act,
    )
    if has_existing:
        return ffi(lhs, rg_cast, ru_cast, tile_group, tile_row_start, tile_row_count, existing_out)
    return ffi(lhs, rg_cast, ru_cast, tile_group, tile_row_start, tile_row_count)


def _select_vjp_fwd_tile(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    dtype,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
) -> tuple[bool, int, int, int, int, int]:
    """Deterministically pick ``(use_sm100, BM, BN, BK, threads, num_stages)`` for VJP forward."""
    if _can_use_sm100_tmem_fwd(m, n, k, num_groups, dtype, is_gated=False, block_m=block_m):
        bm, bn, bk, threads, num_stages = _select_sm100_fwd_tile(
            m, n, k, num_groups, dtype, block_m=block_m, block_n=block_n, block_k=block_k, is_gated=False
        )
        return True, bm, bn, bk, threads, num_stages
    bm, bn, bk, threads, num_stages = _legacy_select_fwd_tile(
        m, n, k, num_groups, dtype, block_m=block_m, block_n=block_n, block_k=block_k, is_gated=False
    )
    return False, bm, bn, bk, threads, num_stages


def _dispatch_fwd_with_schedule(
    use_sm100: bool,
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
    """Route a scheduled forward/``dlhs`` execution to SM100 TMEM or the legacy kernel."""
    if use_sm100:
        return _run_fwd_sm100_with_schedule(
            lhs,
            rhs,
            tile_group,
            tile_row_start,
            tile_row_count,
            existing_out,
            transpose_rhs=transpose_rhs,
            out_dtype=out_dtype,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            threads=threads,
            num_stages=num_stages,
            fuse_act=fuse_act,
        )
    return _legacy_run_fwd_with_schedule(
        lhs,
        rhs,
        tile_group,
        tile_row_start,
        tile_row_count,
        existing_out,
        transpose_rhs=transpose_rhs,
        out_dtype=out_dtype,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        threads=threads,
        num_stages=num_stages,
        fuse_act=fuse_act,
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
    use_sm100, bm, bn, bk, threads, num_stages = _select_vjp_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
    )
    group_starts, group_ends, tile_group, tile_row_start, tile_row_count, num_active_tiles = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )

    if fuse_act is None:
        out = _dispatch_fwd_with_schedule(
            use_sm100,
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
        out = _dispatch_fwd_with_schedule(
            use_sm100,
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
        out = jax.ad_checkpoint.checkpoint_name(out, "moe_up_fwd")
        saved_act = out
    else:
        pre = _dispatch_fwd_with_schedule(
            use_sm100,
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
        pre = jax.ad_checkpoint.checkpoint_name(pre, "moe_up_fwd")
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

    _, fwd_bm, _, _, _, _ = _select_vjp_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
    )

    if _can_use_sm100_tmem_fwd(m, k, n, num_groups, lhs.dtype, is_gated=False, block_m=int(block_m)):
        use_sm100_dlhs = True
        dlhs_bm, dlhs_bn, dlhs_bk, dlhs_threads, dlhs_stages = _select_sm100_fwd_tile(
            m,
            k,
            n,
            num_groups,
            lhs.dtype,
            block_m=fwd_bm if fwd_bm >= 64 else 0,
            block_n=0,
            block_k=0,
            is_gated=False,
        )
    else:
        use_sm100_dlhs = False
        avg_rows = m / max(num_groups, 1)
        if fwd_bm >= 64 and avg_rows >= 64.0 and k >= 512 and jnp.dtype(lhs.dtype).itemsize <= 2:
            dlhs_bn_hint = 256
        elif avg_rows <= 16.0:
            dlhs_bn_hint = 64
        else:
            dlhs_bn_hint = 128 if k > 64 else 64
        dlhs_bm, dlhs_bn, dlhs_bk, dlhs_threads, dlhs_stages = _legacy_select_fwd_tile(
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

    dlhs = _dispatch_fwd_with_schedule(
        use_sm100_dlhs,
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

    if _can_use_sm100_tmem_drhs(m, n, k, num_groups, lhs.dtype):
        drhs_bm, drhs_bk, drhs_bn, drhs_threads, drhs_stages = _select_sm100_drhs_tile(
            m, n, k, num_groups, lhs.dtype, transpose_rhs=bool(transpose_rhs)
        )
        drhs = _get_rhs_bwd_sm100_ffi(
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
        if m >= drhs_bm:
            drhs = _get_rhs_bwd_sm100_tail_ffi(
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
            )(lhs, grad_lhs_dtype, group_starts, group_ends, drhs)
    else:
        drhs_bm, drhs_bk, drhs_bn, drhs_threads, drhs_stages = _legacy_select_drhs_tile(
            m, n, k, num_groups, lhs.dtype, transpose_rhs=bool(transpose_rhs)
        )
        drhs = _legacy_get_rhs_bwd(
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
    """Differentiable grouped matmul with Blackwell SM100 TMEM + ``tcgen05`` forward/VJP.

    Args:
        lhs: ``(m, k)`` activation matrix.
        rhs: ``(num_groups, k, n)`` or ``(num_groups, n, k)`` weight tensor.
        group_sizes: ``(num_groups,)`` or ``(num_shards,)`` int32 row counts.
        preferred_element_type: Output dtype (defaults to ``lhs.dtype``).
        group_offset: Optional shard starting offset into ``group_sizes``.
        existing_out: Optional ``(m, out_n)`` accumulator tensor.
        transpose_rhs: If ``True``, ``rhs`` is stored in ``(G, n, k)`` layout.
        block_m: Optional tile height hint (``<= 0`` selects adaptive default).
        block_n: Optional tile width hint (``<= 0`` selects adaptive default).
        block_k: Optional tile depth hint (``<= 0`` selects adaptive default).
        fuse_act: Optional fused activation (``"relu2"``, ``"silu"``, ``"gelu"``,
            ``"swiglu"``, ``"geglu"``).

    Returns:
        ``(m, out_n)`` output array in ``preferred_element_type`` (or ``lhs.dtype``).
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
    "_can_use_sm100_tmem_drhs",
    "_can_use_sm100_tmem_fwd",
    "_get_fwd_sm100_ffi",
    "_get_rhs_bwd_sm100_ffi",
    "_is_sm100_blackwell",
    "_select_sm100_drhs_tile",
    "_select_sm100_fwd_tile",
    "can_use_sm100_dual_gated_fwd",
    "grouped_matmul_dual_gated_tilelang",
    "grouped_matmul_tilelang",
    "grouped_matmul_trainable_tilelang",
]
