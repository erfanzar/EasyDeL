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

"""Tile-scheduled active-only Triton forward kernels for grouped matrix multiplication.

Instead of launching ``(num_groups, cdiv(M, BM), cdiv(N, BN))`` programs (which
wastes up to ``num_groups``x CTAs on sparse MoE routing), this module computes
compact per-group tile prefix sums on device in a single fused 1-CTA Triton
schedule kernel and launches either:

- **Large-M compute-bound prefill/training** (``M >= 4096`` and ``avg_rows >= 64``):
  a ``G``-CTA tile-table expansion kernel writing L1/L2-resident
  ``(TileGroup, TileRowStart, TileRowEnd)`` arrays followed by a **persistent
  SM-count CTA kernel** (``grid = (num_sms * ctas_per_sm,)``) with
  ``tl.range(..., flatten=True)`` cross-tile software pipelining, O(1) tile
  metadata lookup (zero binary search in the hot loop), scalar 64-bit base
  pointers with 32-bit inner offsets, and streaming ``eviction_policy="evict_first"``
  output stores to keep expert weights ``W[g]`` L2-resident.
- **Small/medium-M decode and gated paths** (``M < 4096`` or ``avg_rows < 64``):
  active-only tile-scheduled GEMM, deterministic Split-K decode, and zero-padding
  row-indexed GEMV Split-K for ultra-sparse decode (``M <= 32, avg_rows <= 1.0``).

Blackwell/Hopper optimizations:
- Dynamic per-architecture SMEM budgeting (196 KiB on SM90/SM100+, 160 KiB on
  A100 SM80, 99 KiB on SM86/SM89) unlocking 4-stage ``128x256x64`` /
  ``256x128x64`` (192 KiB) and 5-stage ``128x128x64`` (160 KiB) compute tiles.
- Native single-instruction ``tcgen05.mma.m128n256k16`` preference on Blackwell
  SM100/SM103 (``128x256x64``, ``num_warps=8, num_stages=4``) with persistent
  hoisted ``tcgen05.alloc`` and TMEM accumulator double-buffering across tiles.
- Unmasked full-tile async ``LHS``/``RHS`` loads via safe row/column clamping
  on non-contiguous axes, explicit ``tl.max_contiguous`` / ``tl.multiple_of``
  vectorization hints for 128-bit ``cp.async.cg``, and streaming
  ``eviction_policy="evict_first"`` on write-only outputs (and decode weights).
- High-occupancy ``16x64x64`` (40 KiB SMEM -> 5 CTAs/SM = 20 warps/SM on B300)
  with contiguous ``GROUP_SIZE_M=1`` expert scheduling for diverse MoE decode
  (``avg_rows <= 8``), deterministic balanced Split-K, and a fused Split-K
  reduction/activation/``existing_out`` epilogue kernel.
- Fused FP32 epilogue activations (``"relu2"``, ``"silu"``, ``"gelu"``) and
  dual-accumulator fused gated activations (``"swiglu"``, ``"geglu"``).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from ....callib import cdiv, triton_call

_SMEM_BUDGET_BYTES = 160 * 1024
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES = 196 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES = 99 * 1024
_GROUP_SIZE_M = 8
_SPLITK_REDUCE_BN = 256
_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)

_FUSE_ACT_NONE = 0
_FUSE_ACT_RELU2 = 1
_FUSE_ACT_SILU = 2
_FUSE_ACT_GELU = 3
_FUSE_ACT_SWIGLU = 4
_FUSE_ACT_GEGLU = 5
_FUSE_ACT_CLAMPED_SWIGLU = 6

_FUSE_ACT_NAME_TO_ID: dict[str | None, int] = {
    None: _FUSE_ACT_NONE,
    "relu2": _FUSE_ACT_RELU2,
    "silu": _FUSE_ACT_SILU,
    "gelu": _FUSE_ACT_GELU,
    "swiglu": _FUSE_ACT_SWIGLU,
    "geglu": _FUSE_ACT_GEGLU,
}
_GATED_FUSE_ACTS = frozenset({"swiglu", "geglu"})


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
        from ....callib._triton_call import _get_cuda_compute_capability

        return int(_get_cuda_compute_capability(0))
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture.

    Hopper/Blackwell (SM90/SM100+) expose 228 KiB per SM (budgeted to 196 KiB);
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
def _get_physical_smem_bytes() -> int:
    """Return physical per-SM shared memory capacity in bytes for CTA occupancy sizing."""
    cc_int = _get_compute_capability()
    if cc_int is None:
        return 164 * 1024
    if cc_int >= 90:
        return 228 * 1024
    if cc_int == 80:
        return 164 * 1024
    return 100 * 1024


@functools.lru_cache(maxsize=1)
def _get_num_sms() -> int:
    """Return the SM count of the active GPU (cached; defaults to 148 for Blackwell B300)."""
    try:
        if jax.default_backend() != "gpu":
            return 148
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(0)
            if isinstance(props, dict) and int(props.get("multiprocessor_count", 0)) > 0:
                return int(props["multiprocessor_count"])
        except Exception:
            pass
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


def _select_persistent_ctas(
    bm: int,
    bn: int,
    bk: int,
    itemsize: int,
    num_stages: int,
    max_tiles: int,
    *,
    rhs_factor: int = 1,
    num_ctas: int = 1,
) -> int:
    """Choose persistent program count matching SM capacity, cluster size, and SMEM occupancy.

    On multi-GPU Blackwell nodes (``num_sms > 132`` and ``device_count > 1``), reserves
    16 SMs for asynchronous NCCL NVLink collectives (AllGather/ReduceScatter) so persistent
    MoE GEMMs do not serialize FSDP/EP communication behind full-chip CTA waves.
    """
    num_sms = _get_num_sms()
    if num_sms > 132:
        try:
            if jax.device_count("gpu") > 1:
                num_sms = max(132, num_sms - 16)
        except Exception:
            pass
    cluster = max(1, int(num_ctas))
    smem_per_cta = ((bm // cluster) * bk + rhs_factor * bk * (bn // cluster)) * itemsize * num_stages
    phys_smem = _get_physical_smem_bytes()
    ctas_per_sm = 2 if (cluster == 1 and (smem_per_cta + 4 * 1024) * 2 <= phys_smem) else 1
    max_programs = max(1, (num_sms // cluster) * ctas_per_sm)
    return max(1, min(max_programs, max_tiles))


def _has_blackwell_tma_runtime() -> bool:
    """Return True when Blackwell SM100+ CUDA-Graph-safe Triton TMA is available.

    Triton 3.6's on-device ``tl.make_tensor_descriptor`` emits a trailing
    ``profile_scratch`` parameter alongside ``global_scratch`` and causes
    ``jax_cuda13_plugin`` to invoke ``cuMemAllocAsync`` per launch (breaking
    XLA CUDA-Graph capture and misaligning/deadlocking persistent kernels).
    Keep Triton on its rock-solid 1,050+ TF ``cp.async`` persistent path until
    host-encoded ``create_tma_descriptor_parameter`` descriptors are wired.
    """
    return False


def _can_use_fwd_tma(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    itemsize: int,
    bm: int,
    bn: int,
    bk: int,
    *,
    transpose_rhs: bool,
    has_existing_out: bool,
    use_ieee_dot: bool,
) -> bool:
    """Return True when Blackwell TMA + warp-specialized persistent forward GEMM is safe and aligned."""
    if has_existing_out or use_ieee_dot or itemsize > 2:
        return False
    if not _has_blackwell_tma_runtime():
        return False
    if (k * itemsize) % 16 != 0 or (n * itemsize) % 16 != 0:
        return False
    if (k % 16) != 0 or (n % 16) != 0:
        return False
    # Non-transposed RHS uses a single 2D TMA descriptor [G * K, N]; requiring K % BK == 0
    # guarantees the final K-tile of expert g never reads across into expert g + 1.
    if not transpose_rhs and (k % bk) != 0:
        return False
    # Hardware TMA descriptor coordinates are signed 32-bit ints; box dims are <= 256.
    if m >= (1 << 31) or num_groups * max(k, n) >= (1 << 31):
        return False
    if bm > 256 or bn > 256 or bk > 256:
        return False
    return True


def _parse_fuse_act(fuse_act: str | None) -> tuple[str | None, int, bool, float | None]:
    """Validate and canonicalize ``fuse_act`` into ``(name, act_id, is_gated, act_limit)``."""
    if fuse_act is None:
        return None, _FUSE_ACT_NONE, False, None
    name = str(fuse_act).strip().lower()
    if name.startswith("clamped_swiglu:"):
        raw_limit = name.split(":", 1)[1].strip()
        try:
            lim = float(raw_limit)
        except ValueError as err:
            raise ValueError(f"Invalid clamped_swiglu limit in fuse_act={fuse_act!r}.") from err
        if not math.isfinite(lim) or lim <= 0.0:
            raise ValueError(f"clamped_swiglu limit must be positive and finite, got {lim!r}.")
        return f"clamped_swiglu:{lim!r}", _FUSE_ACT_CLAMPED_SWIGLU, True, lim
    if name not in _FUSE_ACT_NAME_TO_ID or name is None:
        supported = ", ".join(sorted(k for k in _FUSE_ACT_NAME_TO_ID if k is not None))
        raise ValueError(
            f"Unsupported fuse_act {fuse_act!r} for Triton grouped_matmul; "
            f"expected one of: {supported}, clamped_swiglu:<limit>."
        )
    return name, _FUSE_ACT_NAME_TO_ID[name], name in _GATED_FUSE_ACTS, None


def _normalize_fuse_act(fuse_act: str | None) -> tuple[str | None, int, bool]:
    """Validate and canonicalize ``fuse_act`` into ``(name, act_id, is_gated)``."""
    name, act_id, is_gated, _ = _parse_fuse_act(fuse_act)
    return name, act_id, is_gated


def _apply_fuse_act_jax(x: jax.Array, fuse_act: str | None) -> jax.Array:
    """Apply a supported unary or gated activation in FP32 (for Split-K epilogue / fallback)."""
    if fuse_act is None:
        return x
    canonical, act_id, _, act_limit = _parse_fuse_act(fuse_act)
    xf = x.astype(jnp.float32)
    if canonical == "relu2":
        r = jnp.maximum(xf, 0.0)
        return r * r
    if canonical == "silu":
        return jax.nn.silu(xf)
    if canonical == "gelu":
        return jax.nn.gelu(xf, approximate=True)
    if canonical == "swiglu":
        gate, up = jnp.split(xf, 2, axis=-1)
        return jax.nn.silu(gate) * up
    if canonical == "geglu":
        gate, up = jnp.split(xf, 2, axis=-1)
        return jax.nn.gelu(gate, approximate=True) * up
    if act_id == _FUSE_ACT_CLAMPED_SWIGLU and act_limit is not None:
        gate, up = jnp.split(xf, 2, axis=-1)
        return jax.nn.silu(jnp.minimum(gate, act_limit)) * jnp.clip(up, -act_limit, act_limit)
    raise ValueError(f"Unsupported fuse_act: {fuse_act!r}")


def _is_pow2(value: int) -> bool:
    """Return True if *value* is a positive power of two."""
    return value > 0 and (value & (value - 1)) == 0


def _next_pow2(value: int) -> int:
    """Return the smallest power of two greater than or equal to *value*."""
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _use_ieee_dot(dtype: jnp.dtype, precision: jax.lax.PrecisionLike) -> bool:
    """Return True when FP32 dots should request exact IEEE FP32 precision."""
    if jnp.dtype(dtype) != jnp.float32:
        return False
    if precision is None:
        return True
    if isinstance(precision, str):
        return precision.lower() in ("highest", "high", "float32", "f32_f32_f32")
    if isinstance(precision, tuple):
        return any(_use_ieee_dot(dtype, p) for p in precision)
    if precision in (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGH):
        return True
    if precision == jax.lax.Precision.DEFAULT:
        default_prec = getattr(jax.config, "jax_default_matmul_precision", None)
        if isinstance(default_prec, str) and default_prec.lower() in ("highest", "high", "float32"):
            return True
    name = getattr(precision, "name", "")
    return "F32_F32_F32" in str(name).upper()


def _resolve_tiling_hint(
    tiling: tuple[int, int, int] | Callable[[int, int, int], tuple[int, int, int] | None] | None,
    m: int,
    k: int,
    n: int,
) -> tuple[int, int, int] | None:
    """Normalize a ``(tm, tk, tn)`` tuple or ``LutFn`` into a hashable 3-tuple or ``None``."""
    if callable(tiling):
        tiling = tiling(m, k, n)
    if tiling is None:
        return None
    if not isinstance(tiling, (tuple, list)) or len(tiling) != 3 or any(v is None for v in tiling):
        return None
    tm, tk, tn = (int(v) for v in tiling)
    if tm <= 0 or tk <= 0 or tn <= 0:
        return None
    return (tm, tk, tn)


def _select_fwd_tile(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    dtype: jnp.dtype,
    tiling: tuple[int, int, int] | None = None,
    *,
    is_gated: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select SMEM-safe ``(BM, BN, BK, num_warps, num_stages)`` for forward GMM.

    Honors valid power-of-2 GPU ``(tm, tk, tn)`` hints when provided (treating
    the TPU default ``(128, 128, 128)`` as unhinted so GPU SMEM budgets and
    sparse decode regimes are respected); otherwise adapts to
    ``avg_rows = m / max(num_groups, 1)``, ``N`` tile-quantization efficiency,
    and the active GPU's SMEM capacity.
    """
    itemsize = jnp.dtype(dtype).itemsize
    smem_budget = _get_smem_budget_bytes()
    rhs_factor = 2 if is_gated else 1
    avg_rows = m / max(num_groups, 1)

    if m <= 2048:
        # Small/medium-M decode (M <= 2048, e.g. B=16..128): avoid large training tiles
        # (128x256 / 128x128) that under-saturate B300's 148 SMs, and keep BM strictly
        # monotonic in avg_rows (BM=16 for avg_rows <= 4, BM=32 for 4 < avg_rows <= 16)
        # so 512-expert sparse decode (B=16..64, avg_rows=0.3..1.25) never wastes MMA
        # rows on oversized BM=64 tiles.
        if avg_rows <= 4.0:
            bm, bn, bk, num_warps, num_stages = 16, 64, 64, 4, 3 if is_gated else 4
        elif avg_rows <= 16.0:
            bm, bn, bk, num_warps, num_stages = 32, 64, 64, 4, 3 if is_gated else 4
        else:
            bm = 32 if (m <= 256 and avg_rows <= 32.0) else 64
            bk = 64
            num_warps = 4
            num_sms = _get_num_sms()
            est_m_tiles = _estimate_active_m_tiles(m, bm, num_groups)
            if not is_gated and est_m_tiles * cdiv(n, 128) >= 2 * num_sms and ((n % 128) == 0 or n >= 2048):
                bn, num_stages = 128, 4
            else:
                bn, num_stages = 64, 3 if is_gated else 4
    elif avg_rows <= 4.0:
        # Memory-bound sparse decode: BM=16, BN=64 cuts SMEM to 40 KiB (5 CTAs/SM = 20 warps/SM
        # on B300 vs 3 CTAs/SM for BN=128), doubles CTAs to eliminate TP wave
        # quantization, and aligns cleanly with 64-multiple widths like N=1856.
        bm, bn, bk, num_warps, num_stages = 16, 64, 64, 4, 3 if is_gated else 4
    elif avg_rows <= 8.0:
        bm, bn, bk, num_warps, num_stages = 32, 64, 64, 4, 3 if is_gated else 4
    elif avg_rows <= 24.0:
        # Medium-sparse batch: BM=32 prevents Poisson tail spillover from loading
        # expert weights twice while keeping SMEM at 80 KiB (2 CTAs/SM).
        bm, bn, bk, num_warps, num_stages = 32, 128, 64, 4, 3 if is_gated else 4
    elif avg_rows <= 64.0:
        bm, bn, bk, num_warps, num_stages = 64, 128, 64, 4, 3 if is_gated else 4
    else:
        if not is_gated and itemsize <= 2 and n >= 512 and m >= 2048 and smem_budget >= 144 * 1024:
            # On Blackwell SM100+ (tcgen05 cta_group::1 max M=128, N=256), 128x256x64 emits
            # single native tcgen05.mma.m128n256k16 instructions (4 MMAs/K-step, 256-wide
            # coalesced B/Out) whereas 256x128x64 splits M into two m128n128k16 halves
            # (8 MMAs/K-step). Prefer 128x256x64 on Blackwell unless 256x128x64 saves >8%
            # N-tile quantization waste; keep 2% threshold on Hopper/Ampere.
            eff_128_256 = (n / (cdiv(n, 256) * 256)) * min(1.0, avg_rows / (max(1.0, (avg_rows + 64.0) / 128.0) * 128.0))
            eff_256_128 = (n / (cdiv(n, 128) * 128)) * min(
                1.0, avg_rows / (max(1.0, (avg_rows + 128.0) / 256.0) * 256.0)
            )
            stages_large = 4 if smem_budget >= 192 * 1024 else 3
            cc_int = _get_compute_capability()
            switch_margin = 0.08 if (cc_int is not None and cc_int >= 100) else 0.02
            if avg_rows >= 512.0 and (n % 256) != 0 and eff_256_128 > eff_128_256 + switch_margin:
                bm, bn, bk, num_warps, num_stages = 256, 128, 64, 8, stages_large
            else:
                bm, bn, bk, num_warps, num_stages = 128, 256, 64, 8, stages_large
        elif not is_gated and itemsize <= 2 and smem_budget >= 128 * 1024:
            bm, bn, bk, num_warps, num_stages = 128, 128, 64, 8, 5 if smem_budget >= 192 * 1024 else 4
        else:
            bm, bn, bk, num_warps, num_stages = 128, 128, 64, 8, 4 if smem_budget >= 192 * 1024 else 3

    # Shrink BN/BK for tiny dimensions while keeping Triton tl.dot >= 16.
    bn = min(bn, max(16, _next_pow2(n)))
    bk = min(bk, max(16, _next_pow2(k)))

    if tiling is not None and tiling != (128, 128, 128):
        tm, tk, tn = tiling
        if _is_pow2(tm) and _is_pow2(tk) and _is_pow2(tn) and 16 <= tm <= 256 and 16 <= tk <= 128 and 16 <= tn <= 256:
            bm, bk, bn = tm, tk, tn
            if is_gated and bn > 128:
                bn = 128
            num_warps = 8 if (bm * bn >= 16384) else 4
            if not is_gated and bm * bn == 16384 and smem_budget >= 192 * 1024:
                num_stages = 5
            elif is_gated and bm * bn < 16384:
                num_stages = 3
            else:
                num_stages = 4

    if is_gated and bn > 128:
        bn = 128

    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and num_stages > 2:
        num_stages -= 1
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bk > 32:
        bk //= 2
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bn > 64:
        bn //= 2
    while (bm * bk + rhs_factor * bk * bn) * itemsize * num_stages > smem_budget and bm > 64:
        bm //= 2
    if bm * bn < 16384 and num_warps > 4:
        num_warps = 4
    return bm, bn, bk, num_warps, num_stages


def _select_gemv_tile(
    k: int,
    n_rhs: int,
    dtype: jnp.dtype,
) -> tuple[int, int, int, int]:
    """Select SMEM-safe ``(BN, BK, num_warps, num_stages)`` for row-indexed GEMV Split-K.

    Uses ``BK = 32, BN = 64`` (2048 FP32 accumulators = 16 regs/thread across 4 warps)
    so the K-loop accumulates purely in registers and performs only ONE ``tl.sum``
    reduction after the entire K-split finishes instead of one SMEM barrier per K-tile.
    """
    bn = min(64, max(16, _next_pow2(n_rhs)))
    bk = 32 if k >= 32 else max(16, _next_pow2(k))
    num_warps = 4
    num_stages = 4

    itemsize = jnp.dtype(dtype).itemsize
    avail_smem = max(32 * 1024, _get_smem_budget_bytes() - 4 * 1024)
    while (bk + bk * bn) * itemsize * num_stages > avail_smem and num_stages > 2:
        num_stages -= 1
    return bn, bk, num_warps, num_stages


def _estimate_active_m_tiles(m: int, bm: int, num_groups: int) -> int:
    """Estimate expected active M-tiles under uniform MoE routing (coupon collector)."""
    if num_groups <= 1:
        return max(1, cdiv(m, bm))
    # Expected number of non-empty groups when m rows are routed across num_groups.
    p_empty = ((num_groups - 1.0) / num_groups) ** m
    est_active_groups = max(1.0, num_groups * (1.0 - p_empty))
    extra_tiles = max(0.0, (m - est_active_groups * bm) / max(1, bm))
    return max(1, min(m, int(est_active_groups + extra_tiles + 0.5)))


def _select_fwd_split_k(
    m: int,
    k: int,
    n_rhs: int,
    num_groups: int,
    bm: int,
    bn: int,
    bk: int,
    *,
    is_gemv: bool = False,
) -> int:
    """Select deterministic Split-K factor for tiny-batch MoE decode.

    When ``avg_rows <= 8`` and the expected active CTA grid is too small to
    saturate Blackwell B300's 148 SMs (``< 444`` CTAs / 3 waves for tile-scheduled
    decode, or ``< 888`` CTAs for the row-indexed GEMV path), splits the
    K-reduction across up to 8 parallel CTAs per output tile while keeping the
    FP32 partial buffer L2-resident (``<= 16 MiB``).
    """
    avg_rows = m / max(num_groups, 1)
    if k < 1024:
        return 1
    if avg_rows > 8.0:
        # For small-M decode (M <= 2048) with few groups (e.g. G=1..8), engage
        # deterministic Split-K only when the active CTA grid leaves SMs idle.
        if m > 2048 or is_gemv:
            return 1
        num_sms = _get_num_sms()
        est_pid_m = _estimate_active_m_tiles(m, bm, num_groups)
        num_pid_n = cdiv(n_rhs, bn)
        base_ctas = est_pid_m * num_pid_n
        if base_ctas >= num_sms:
            return 1
        total_k_tiles = cdiv(k, bk)
        max_splits = min(4, total_k_tiles // 4)
        if max_splits < 2:
            return 1
        target_splits = cdiv(4 * num_sms, max(1, base_ctas))
        split_k = min(4, _next_pow2(target_splits))
        while split_k > max_splits:
            split_k //= 2
        while split_k > 1 and split_k * m * n_rhs * 4 > 16 * 1024 * 1024:
            split_k //= 2
        return max(1, split_k)
    est_pid_m = m if is_gemv else _estimate_active_m_tiles(m, bm, num_groups)
    num_pid_n = cdiv(n_rhs, bn)
    base_ctas = est_pid_m * num_pid_n
    cta_threshold = 888 if is_gemv else 444
    if base_ctas >= cta_threshold:
        return 1
    total_k_tiles = cdiv(k, bk)
    min_tiles_per_split = 2 if is_gemv else 4
    max_splits = min(8, total_k_tiles // min_tiles_per_split)
    if max_splits < 2:
        return 1
    # Target ~888 CTAs (~6 waves across 148 B300 SMs) for HBM3e saturation.
    target_splits = cdiv(888, max(1, base_ctas))
    split_k = min(8, _next_pow2(target_splits))
    while split_k > max_splits:
        split_k //= 2
    while split_k > 1 and split_k * m * n_rhs * 4 > 16 * 1024 * 1024:
        split_k //= 2
    return max(1, split_k)


def _max_m_tiles(m: int, bm: int, num_groups: int) -> int:
    """Return a tight compile-time upper bound on ``active_tiles + tail_tiles``."""
    return max(1, min(m, cdiv(m, bm) + num_groups))


@triton.jit
def _grouped_matmul_schedule_kernel(
    GroupSizes,
    GroupOffset,
    GroupStarts,
    GroupEnds,
    TileEnds,
    M: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    G_PAD: tl.constexpr,
    BM: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
):
    """Single-CTA fused schedule builder computing clamped bounds and tile prefix sums."""
    offs = tl.arange(0, G_PAD)
    mask = offs < G
    if HAS_OFFSET:
        raw_off = tl.load(GroupOffset)
        offset = tl.maximum(0, tl.minimum(raw_off, GS - G))
    else:
        offset = 0
    sz = tl.load(GroupSizes + offset + offs, mask=mask, other=0)
    sz = tl.maximum(sz, 0)
    raw_ends = tl.cumsum(sz, axis=0)
    raw_starts = raw_ends - sz
    g_ends = tl.minimum(raw_ends, M)
    g_starts = tl.minimum(raw_starts, M)
    clamped = g_ends - g_starts
    tiles = (clamped + (BM - 1)) // BM
    t_ends = tl.cumsum(tiles, axis=0)
    tl.store(GroupStarts + offs, g_starts, mask=mask)
    tl.store(GroupEnds + offs, g_ends, mask=mask)
    tl.store(TileEnds + offs, t_ends, mask=mask)


def _compute_group_bounds(
    group_sizes: jax.Array,
    num_groups: int,
    m: int,
    group_offset: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Slice local group sizes at ``group_offset`` and compute clamped ``[G]`` row bounds.

    Pure on-device prefix sum with zero host synchronization. Handles ``None``,
    0-D, and 1-D ``group_offset`` arrays identically to XLA grouped matmul v3.
    """
    g_sizes = jnp.asarray(group_sizes, dtype=jnp.int32)
    if group_offset is None:
        local_sizes = g_sizes[:num_groups]
    else:
        offset = jnp.asarray(group_offset, dtype=jnp.int32).reshape(-1)[0]
        local_sizes = jax.lax.dynamic_slice_in_dim(g_sizes, offset, num_groups, axis=0)
    nonneg_sizes = jnp.maximum(local_sizes, 0)
    raw_ends = jnp.cumsum(nonneg_sizes, dtype=jnp.int32)
    raw_starts = raw_ends - nonneg_sizes
    group_ends = jnp.minimum(raw_ends, m)
    group_starts = jnp.minimum(raw_starts, m)
    clamped_sizes = group_ends - group_starts
    return group_starts, group_ends, clamped_sizes


def _compute_group_schedule(
    group_sizes: jax.Array,
    num_groups: int,
    m: int,
    bm: int,
    group_offset: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(group_starts, group_ends, tile_ends)`` in one fused 1-CTA Triton kernel.

    Replaces two serial XLA ``cumsum`` kernels + elementwise glue with a single
    register-resident scan for ``1 <= num_groups <= 1024`` (falling back to JAX
    for larger group counts).
    """
    g_sizes = jnp.asarray(group_sizes, dtype=jnp.int32)
    gs = int(g_sizes.shape[0])
    if 1 <= num_groups <= 1024 and gs >= num_groups:
        offset_arg = None if group_offset is None else jnp.asarray(group_offset, dtype=jnp.int32).reshape(-1)
        out_spec = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
        group_starts, group_ends, tile_ends = triton_call(
            g_sizes,
            offset_arg,
            kernel=_grouped_matmul_schedule_kernel,
            out_shape=(out_spec, out_spec, out_spec),
            grid=(1,),
            name="ejkernel::triton::grouped_matmul_schedule",
            num_warps=4,
            num_stages=1,
            M=m,
            G=num_groups,
            GS=gs,
            G_PAD=max(16, _next_pow2(num_groups)),
            BM=bm,
            HAS_OFFSET=offset_arg is not None,
        )
        return group_starts, group_ends, tile_ends

    group_starts, group_ends, clamped_sizes = _compute_group_bounds(g_sizes, num_groups, m, group_offset)
    tiles_per_group = (clamped_sizes + (bm - 1)) // bm
    tile_ends = jnp.cumsum(tiles_per_group, dtype=jnp.int32)
    return group_starts, group_ends, tile_ends


@triton.jit
def _load_rhs_unmasked(ptrs, STREAM_RHS: tl.constexpr):
    """Load an unmasked RHS tile with optional L2 streaming eviction hint."""
    if STREAM_RHS:
        val = tl.load(ptrs, eviction_policy="evict_first")
    else:
        val = tl.load(ptrs)
    return val


@triton.jit
def _load_rhs_masked(ptrs, mask, STREAM_RHS: tl.constexpr):
    """Load a masked RHS tile with optional L2 streaming eviction hint."""
    if STREAM_RHS:
        val = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
    else:
        val = tl.load(ptrs, mask=mask, other=0.0)
    return val


@triton.jit
def _tanh_safe(x):
    """Overflow-safe ``tanh(x)`` via ``exp2(-2 * log2(e) * |x|)`` (portable CUDA/ROCm)."""
    NEG_TWO_LOG2E: tl.constexpr = -2.8853900817779268
    ax = tl.abs(x)
    z = tl.math.exp2(NEG_TWO_LOG2E * ax)
    t = (1.0 - z) / (1.0 + z)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _apply_unary_act(acc, ACT_ID: tl.constexpr):
    """Apply an FP32 unary activation epilogue before output cast."""
    if ACT_ID == 1:  # relu2
        r = tl.maximum(acc, 0.0)
        return r * r
    elif ACT_ID == 2:  # silu
        return acc * tl.sigmoid(acc)
    elif ACT_ID == 3:  # gelu (tanh approximation)
        inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        return 0.5 * acc * (1.0 + _tanh_safe(inner))
    return acc


@triton.jit
def _apply_gated_act(acc_gate, acc_up, ACT_ID: tl.constexpr, ACT_LIMIT: tl.constexpr):
    """Apply an FP32 gated activation epilogue on ``(gate, up)`` accumulators."""
    if ACT_ID == 4:  # swiglu
        return (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    if ACT_ID == 6:  # clamped_swiglu: silu(min(gate, limit)) * clamp(up, -limit, limit)
        lim = tl.full((), ACT_LIMIT, dtype=tl.float32)
        g_c = tl.minimum(acc_gate, lim)
        u_c = tl.maximum(tl.minimum(acc_up, lim), -lim)
        return (g_c * tl.sigmoid(g_c)) * u_c
    # ACT_ID == 5: geglu
    inner = 0.7978845608028654 * (acc_gate + 0.044715 * acc_gate * acc_gate * acc_gate)
    return (0.5 * acc_gate * (1.0 + _tanh_safe(inner))) * acc_up


@triton.jit
def _grouped_matmul_expand_tiles_kernel(
    GroupStarts,
    GroupEnds,
    TileEnds,
    TileGroup,
    TileRowStart,
    TileRowEnd,
    M: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Expand per-group tile bounds into O(1) per-M-tile lookup arrays.

    Launches ``G`` CTAs; each expert ``g`` writes its ``[tile_start_g, tile_end_g)``
    slice of ``(TileGroup, TileRowStart, TileRowEnd)`` in parallel so persistent
    GEMM CTAs replace ``ceil(log2(G))`` serial binary-search loads with 3
    independent L1-cached scalar loads.
    """
    g = tl.program_id(0)
    t_end = tl.load(TileEnds + g)
    prev_g = tl.maximum(g - 1, 0)
    t_start = tl.where(g > 0, tl.load(TileEnds + prev_g), 0)
    count = t_end - t_start
    if count <= 0:
        return
    g_start = tl.load(GroupStarts + g)
    g_end = tl.minimum(tl.load(GroupEnds + g), M)
    offs = tl.arange(0, BLOCK_T)
    zeros = tl.zeros((BLOCK_T,), dtype=tl.int32)
    g_vec = zeros + g
    end_vec = zeros + g_end
    for base in range(0, count, BLOCK_T):
        local_t = base + offs
        mask = local_t < count
        out_idx = t_start + local_t
        tl.store(TileGroup + out_idx, g_vec, mask=mask)
        tl.store(TileRowStart + out_idx, g_start + local_t * BM, mask=mask)
        tl.store(TileRowEnd + out_idx, end_vec, mask=mask)


def _expand_persistent_tile_table(
    group_starts: jax.Array,
    group_ends: jax.Array,
    tile_ends: jax.Array,
    *,
    num_groups: int,
    m: int,
    bm: int,
    num_pid_m: int,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Build compact ``[NUM_PID_M]`` tile-to-expert lookup arrays (skipped when ``G == 1``)."""
    if num_groups == 1:
        return None, None, None
    out_spec = jax.ShapeDtypeStruct((num_pid_m,), jnp.int32)
    tile_group, tile_row_start, tile_row_end = triton_call(
        group_starts,
        group_ends,
        tile_ends,
        kernel=_grouped_matmul_expand_tiles_kernel,
        out_shape=(out_spec, out_spec, out_spec),
        grid=(num_groups,),
        name="ejkernel::triton::grouped_matmul_expand_tiles",
        num_warps=4,
        num_stages=1,
        M=m,
        BM=bm,
        BLOCK_T=128,
    )
    return tile_group, tile_row_start, tile_row_end


@triton.jit
def _grouped_matmul_fwd_persistent_kernel(
    LHS,
    RHS,
    GroupEnds,
    TileEnds,
    TileGroup,
    TileRowStart,
    TileRowEnd,
    ExistingOut,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    NUM_SMS: tl.constexpr,
    K_TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    CLAMP_M: tl.constexpr,
    ACT_ID: tl.constexpr,
    FLATTEN_LOOP: tl.constexpr,
):
    """Persistent SM-count Blackwell/Hopper grouped GEMM with flattened cross-tile pipelining.

    Eliminates per-tile CTA launch/``tcgen05.alloc``/``tcgen05.dealloc`` barriers,
    replaces ``ceil(log2(G))`` serial binary-search loads with O(1) L1 lookup from
    ``(TileGroup, TileRowStart, TileRowEnd)``, pipelines K-loads across tile
    boundaries via ``tl.range(..., flatten=FLATTEN_LOOP)``, uses scalar 64-bit base
    pointers with 32-bit inner offsets, and streams write-only output stores with
    ``eviction_policy="evict_first"`` so expert weights stay L2-resident.
    """
    start_pid = tl.program_id(0)
    active_tiles = tl.load(TileEnds + G - 1)
    num_active_ctas = active_tiles * NUM_PID_N
    num_pid_in_group = GROUP_SIZE_M * NUM_PID_N

    local_m = tl.arange(0, BM)
    local_n = tl.arange(0, BN)
    offs_k0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    offs_k0_n = offs_k0 * N

    for tile_id in tl.range(start_pid, num_active_ctas, NUM_SMS, flatten=FLATTEN_LOOP):
        if GROUP_SIZE_M == 1:
            m_tile_global = tile_id // NUM_PID_N
            pid_n = tile_id % NUM_PID_N
        else:
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = tl.maximum(tl.minimum(active_tiles - first_pid_m, GROUP_SIZE_M), 1)
            pid_in_group = tile_id % num_pid_in_group
            m_tile_global = first_pid_m + (pid_in_group % group_size_m)
            pid_n = pid_in_group // group_size_m

        if G == 1:
            g = tl.zeros((), dtype=tl.int32)
            row_start = m_tile_global * BM
            group_end_g = tl.minimum(tl.load(GroupEnds), M)
        else:
            m_tile_safe = tl.minimum(m_tile_global, NUM_PID_M - 1)
            g = tl.load(TileGroup + m_tile_safe)
            row_start = tl.load(TileRowStart + m_tile_safe)
            group_end_g = tl.load(TileRowEnd + m_tile_safe)

        valid_rows = group_end_g - row_start
        m_mask = local_m < valid_rows
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + local_n, BN), BN)
        n_mask = offs_n < N

        lhs_base = LHS + row_start.to(tl.int64) * K
        rhs_base = RHS + (g.to(tl.int64) * K) * N
        out_base = Out + row_start.to(tl.int64) * N

        if CLAMP_M:
            local_m_load = tl.minimum(local_m, tl.maximum(valid_rows - 1, 0))
            local_m_k = local_m_load * K
        else:
            local_m_k = local_m * K

        if TRANSPOSE_RHS:
            if EVEN_N:
                offs_n_k = offs_n * K
            else:
                offs_n_k = tl.minimum(offs_n, N - 1) * K

        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for ki in range(0, K_TILES):
            k_step = ki * BK
            lhs_ptrs = (lhs_base + k_step) + (local_m_k[:, None] + offs_k0[None, :])
            if TRANSPOSE_RHS:
                rhs_ptrs = (rhs_base + k_step) + (offs_n_k[:, None] + offs_k0[None, :])
            else:
                rhs_ptrs = (rhs_base + ki * (BK * N)) + (offs_k0_n[:, None] + offs_n[None, :])

            if EVEN_K:
                if CLAMP_M:
                    a = tl.load(lhs_ptrs)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = tl.load(rhs_ptrs)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = tl.load(rhs_ptrs)
                    else:
                        b = tl.load(rhs_ptrs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = (k_step + offs_k0) < K
                if CLAMP_M:
                    a = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = tl.load(rhs_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = tl.load(rhs_ptrs, mask=k_mask[:, None], other=0.0)
                    else:
                        b = tl.load(rhs_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)

            if USE_IEEE_DOT:
                acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)

        if ACT_ID != 0:
            acc = _apply_unary_act(acc, ACT_ID)

        out_val = acc.to(Out.dtype.element_ty)
        if EVEN_N:
            out_mask = m_mask[:, None]
        else:
            out_mask = m_mask[:, None] & n_mask[None, :]
        out_offs = local_m[:, None] * N + offs_n[None, :]
        if HAS_EXISTING_OUT:
            ext_base = ExistingOut + row_start.to(tl.int64) * N
            ext = tl.load(ext_base + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
            out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
        tl.store(out_base + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")

    # Handle unassigned trailing rows [total_active_rows, M) if sum(group_sizes) < M.
    total_active_rows = tl.load(GroupEnds + G - 1)
    if total_active_rows < M:
        tail_rows = M - total_active_rows
        num_tail_m = (tail_rows + BM - 1) // BM
        num_tail_tiles = num_tail_m * NUM_PID_N
        for tail_id in range(start_pid, num_tail_tiles, NUM_SMS):
            tail_m = tail_id // NUM_PID_N
            tail_n = tail_id % NUM_PID_N
            row_start = total_active_rows + tail_m * BM
            offs_m = row_start + local_m
            offs_n = tl.max_contiguous(tl.multiple_of(tail_n * BN + local_n, BN), BN)
            if EVEN_N:
                out_mask = offs_m[:, None] < M
            else:
                out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            out_base = Out + row_start.to(tl.int64) * N
            out_offs = local_m[:, None] * N + offs_n[None, :]
            if HAS_EXISTING_OUT:
                ext_base = ExistingOut + row_start.to(tl.int64) * N
                ext = tl.load(ext_base + out_offs, mask=out_mask, other=0.0)
                tl.store(out_base + out_offs, ext.to(Out.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")
            else:
                tl.store(
                    out_base + out_offs,
                    tl.zeros((BM, BN), dtype=Out.dtype.element_ty),
                    mask=out_mask,
                    eviction_policy="evict_first",
                )


@triton.jit
def _grouped_matmul_fwd_tma_persistent_kernel(
    LHS,
    RHS,
    GroupEnds,
    TileEnds,
    TileGroup,
    TileRowStart,
    TileRowEnd,
    ExistingOut,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    NUM_SMS: tl.constexpr,
    K_TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    EVEN_N: tl.constexpr,
    ACT_ID: tl.constexpr,
    FLATTEN_LOOP: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    INNER_WARP_SPECIALIZE: tl.constexpr,
):
    """Blackwell SM100/SM103 TMA + warp-specialized persistent grouped GEMM.

    Constructs two 2D TMA descriptors once before the persistent loop — ``LHS[M, K]``
    and flattened ``RHS[G * K, N]`` (or ``RHS[G * N, K]`` when ``TRANSPOSE_RHS``) —
    so all ``G`` experts share zero-overhead hardware TMA loads with zero per-group
    ``tensormap.replace`` updates. Each row ``r`` of ``Out = LHS @ RHS[g]`` depends
    only on row ``r`` of ``LHS``, so TMA reads across a ragged group boundary never
    corrupt valid rows, and branchless masked ``tl.store`` with ``local_m < valid_rows``
    guarantees a tile from group ``g`` can never overwrite rows of group ``g + 1``.
    """
    start_pid = tl.program_id(0)
    active_tiles = tl.load(TileEnds + G - 1)
    num_active_ctas = active_tiles * NUM_PID_N
    num_pid_in_group = GROUP_SIZE_M * NUM_PID_N

    a_desc = tl.make_tensor_descriptor(
        LHS,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BM, BK],
    )
    if TRANSPOSE_RHS:
        b_desc = tl.make_tensor_descriptor(
            RHS,
            shape=[G * N, K],
            strides=[K, 1],
            block_shape=[BN, BK],
        )
    else:
        b_desc = tl.make_tensor_descriptor(
            RHS,
            shape=[G * K, N],
            strides=[N, 1],
            block_shape=[BK, BN],
        )

    local_m = tl.arange(0, BM)
    local_n = tl.arange(0, BN)

    for tile_id in tl.range(
        start_pid,
        num_active_ctas,
        NUM_SMS,
        flatten=FLATTEN_LOOP,
        warp_specialize=WARP_SPECIALIZE,
    ):
        if GROUP_SIZE_M == 1:
            m_tile_global = tile_id // NUM_PID_N
            pid_n = tile_id % NUM_PID_N
        else:
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = tl.maximum(tl.minimum(active_tiles - first_pid_m, GROUP_SIZE_M), 1)
            pid_in_group = tile_id % num_pid_in_group
            m_tile_global = first_pid_m + (pid_in_group % group_size_m)
            pid_n = pid_in_group // group_size_m

        if G == 1:
            g = tl.zeros((), dtype=tl.int32)
            row_start = m_tile_global * BM
            group_end_g = tl.minimum(tl.load(GroupEnds), M)
        else:
            m_tile_safe = tl.minimum(m_tile_global, NUM_PID_M - 1)
            g = tl.load(TileGroup + m_tile_safe)
            row_start = tl.load(TileRowStart + m_tile_safe)
            group_end_g = tl.load(TileRowEnd + m_tile_safe)

        offs_bn = pid_n * BN
        if TRANSPOSE_RHS:
            b_row_base = g * N + offs_bn
        else:
            b_row_base = g * K

        acc = tl.zeros((BM, BN), dtype=tl.float32)

        if INNER_WARP_SPECIALIZE:
            for ki in tl.range(0, K_TILES, warp_specialize=True):
                offs_k = ki * BK
                a = a_desc.load([row_start, offs_k])
                if TRANSPOSE_RHS:
                    b_t = b_desc.load([b_row_base, offs_k])
                    b = tl.trans(b_t)
                else:
                    b = b_desc.load([b_row_base + offs_k, offs_bn])
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        else:
            for ki in range(0, K_TILES):
                offs_k = ki * BK
                a = a_desc.load([row_start, offs_k])
                if TRANSPOSE_RHS:
                    b_t = b_desc.load([b_row_base, offs_k])
                    b = tl.trans(b_t)
                else:
                    b = b_desc.load([b_row_base + offs_k, offs_bn])
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)

        if ACT_ID != 0:
            acc = _apply_unary_act(acc, ACT_ID)

        valid_rows = group_end_g - row_start
        m_mask = local_m < valid_rows
        offs_n = tl.max_contiguous(tl.multiple_of(offs_bn + local_n, BN), BN)
        if EVEN_N:
            out_mask = m_mask[:, None]
        else:
            out_mask = m_mask[:, None] & (offs_n[None, :] < N)

        out_val = acc.to(Out.dtype.element_ty)
        out_base = Out + row_start.to(tl.int64) * N
        out_offs = local_m[:, None] * N + offs_n[None, :]
        if HAS_EXISTING_OUT:
            ext_base = ExistingOut + row_start.to(tl.int64) * N
            ext = tl.load(ext_base + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
            out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
        tl.store(out_base + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")

    # Handle unassigned trailing rows [total_active_rows, M) if sum(group_sizes) < M.
    total_active_rows = tl.load(GroupEnds + G - 1)
    if total_active_rows < M:
        tail_rows = M - total_active_rows
        num_tail_m = (tail_rows + BM - 1) // BM
        num_tail_tiles = num_tail_m * NUM_PID_N
        for tail_id in range(start_pid, num_tail_tiles, NUM_SMS):
            tail_m = tail_id // NUM_PID_N
            tail_n = tail_id % NUM_PID_N
            row_start = total_active_rows + tail_m * BM
            offs_m = row_start + local_m
            offs_n = tl.max_contiguous(tl.multiple_of(tail_n * BN + local_n, BN), BN)
            if EVEN_N:
                out_mask = offs_m[:, None] < M
            else:
                out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            out_base = Out + row_start.to(tl.int64) * N
            out_offs = local_m[:, None] * N + offs_n[None, :]
            if HAS_EXISTING_OUT:
                ext_base = ExistingOut + row_start.to(tl.int64) * N
                ext = tl.load(ext_base + out_offs, mask=out_mask, other=0.0)
                tl.store(out_base + out_offs, ext.to(Out.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")
            else:
                tl.store(
                    out_base + out_offs,
                    tl.zeros((BM, BN), dtype=Out.dtype.element_ty),
                    mask=out_mask,
                    eviction_policy="evict_first",
                )


@triton.jit
def _grouped_matmul_fwd_kernel(
    LHS,
    RHS,
    GroupStarts,
    GroupEnds,
    TileEnds,
    ExistingOut,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    LOG2_G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    K_TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    CLAMP_M: tl.constexpr,
    STREAM_RHS: tl.constexpr,
    USE_I32_OFFS: tl.constexpr,
    ACT_ID: tl.constexpr,
):
    """Tile-scheduled active-only grouped GEMM with L2 swizzling and optional unary activation."""
    pid = tl.program_id(0)
    if GROUP_SIZE_M == 1:
        m_tile_global = pid // NUM_PID_N
        pid_n = pid % NUM_PID_N
    else:
        num_pid_in_group = GROUP_SIZE_M * NUM_PID_N
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(NUM_PID_M - first_pid_m, GROUP_SIZE_M)
        pid_in_group = pid % num_pid_in_group
        m_tile_global = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

    active_tiles = tl.load(TileEnds + G - 1)
    if m_tile_global >= active_tiles:
        total_active_rows = tl.load(GroupEnds + G - 1)
        tail_tile_idx = m_tile_global - active_tiles
        row_start = total_active_rows + tail_tile_idx * BM
        if row_start >= M:
            return
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m = row_start + tl.arange(0, BM)
        if EVEN_N:
            out_mask = offs_m[:, None] < M
        else:
            out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        out_offs = offs_m[:, None].to(tl.int64) * N + offs_n_i64[None, :]
        if HAS_EXISTING_OUT:
            ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0)
            tl.store(Out + out_offs, ext.to(Out.dtype.element_ty), mask=out_mask)
        else:
            tl.store(Out + out_offs, tl.zeros((BM, BN), dtype=Out.dtype.element_ty), mask=out_mask)
        return

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    n_mask = offs_n < N

    # Find unique active group g with tile_start[g] <= m_tile_global < tile_end[g].
    if G == 1:
        g = tl.zeros((), dtype=tl.int32)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), G - 1, dtype=tl.int32)
        for _ in tl.static_range(LOG2_G):
            mid = (lo + hi) >> 1
            end_mid = tl.load(TileEnds + mid)
            go_left = m_tile_global < end_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        g = lo

    prev_g = tl.maximum(g - 1, 0)
    tile_start_g = tl.where(g > 0, tl.load(TileEnds + prev_g), 0)
    group_start_g = tl.load(GroupStarts + g)
    group_end_g = tl.minimum(tl.load(GroupEnds + g), M)

    local_m = tl.arange(0, BM)
    local_m_tile = m_tile_global - tile_start_g
    row_start = group_start_g + local_m_tile * BM
    valid_rows = group_end_g - row_start
    m_mask = local_m < valid_rows

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if USE_I32_OFFS:
        lhs_base = LHS + row_start.to(tl.int64) * K
        rhs_base = RHS + (g.to(tl.int64) * K) * N
        offs_k0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        if CLAMP_M:
            local_m_load = tl.minimum(local_m, tl.maximum(valid_rows - 1, 0))
            local_m_k = local_m_load * K
        else:
            local_m_k = local_m * K

        if TRANSPOSE_RHS:
            if EVEN_N:
                offs_n_k = offs_n * K
            else:
                offs_n_k = tl.minimum(offs_n, N - 1) * K
        else:
            offs_k0_n = offs_k0 * N

        for ki in range(0, K_TILES):
            k_step = ki * BK
            lhs_ptrs = (lhs_base + k_step) + (local_m_k[:, None] + offs_k0[None, :])
            if TRANSPOSE_RHS:
                rhs_ptrs = (rhs_base + k_step) + (offs_n_k[:, None] + offs_k0[None, :])
            else:
                rhs_ptrs = (rhs_base + ki * (BK * N)) + (offs_k0_n[:, None] + offs_n[None, :])

            if EVEN_K:
                if CLAMP_M:
                    a = tl.load(lhs_ptrs)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = _load_rhs_unmasked(rhs_ptrs, STREAM_RHS)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = _load_rhs_unmasked(rhs_ptrs, STREAM_RHS)
                    else:
                        b = _load_rhs_masked(rhs_ptrs, n_mask[None, :], STREAM_RHS)
            else:
                k_mask = (k_step + offs_k0) < K
                if CLAMP_M:
                    a = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = _load_rhs_masked(rhs_ptrs, k_mask[None, :], STREAM_RHS)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = _load_rhs_masked(rhs_ptrs, k_mask[:, None], STREAM_RHS)
                    else:
                        b = _load_rhs_masked(rhs_ptrs, k_mask[:, None] & n_mask[None, :], STREAM_RHS)

            if USE_IEEE_DOT:
                acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    else:
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m = row_start + local_m
        offs_m_i64 = offs_m.to(tl.int64)

        rhs_base = (g.to(tl.int64) * K) * N
        offs_k0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK).to(tl.int64)
        if CLAMP_M:
            offs_m_load_i64 = tl.minimum(offs_m, group_end_g - 1).to(tl.int64)
            lhs_ptrs = LHS + offs_m_load_i64[:, None] * K + offs_k0[None, :]
        else:
            lhs_ptrs = LHS + offs_m_i64[:, None] * K + offs_k0[None, :]

        if TRANSPOSE_RHS:
            if EVEN_N:
                rhs_ptrs = RHS + rhs_base + offs_n_i64[:, None] * K + offs_k0[None, :]
            else:
                offs_n_load_i64 = tl.minimum(offs_n, N - 1).to(tl.int64)
                rhs_ptrs = RHS + rhs_base + offs_n_load_i64[:, None] * K + offs_k0[None, :]
        else:
            rhs_ptrs = RHS + rhs_base + offs_k0[:, None] * N + offs_n_i64[None, :]

        for k_start in range(0, K, BK):
            if EVEN_K:
                if CLAMP_M:
                    a = tl.load(lhs_ptrs)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = _load_rhs_unmasked(rhs_ptrs, STREAM_RHS)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = _load_rhs_unmasked(rhs_ptrs, STREAM_RHS)
                    else:
                        b = _load_rhs_masked(rhs_ptrs, n_mask[None, :], STREAM_RHS)
            else:
                k_mask = (k_start + tl.arange(0, BK)) < K
                if CLAMP_M:
                    a = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                if TRANSPOSE_RHS:
                    b_t = _load_rhs_masked(rhs_ptrs, k_mask[None, :], STREAM_RHS)
                    b = tl.trans(b_t)
                else:
                    if EVEN_N:
                        b = _load_rhs_masked(rhs_ptrs, k_mask[:, None], STREAM_RHS)
                    else:
                        b = _load_rhs_masked(rhs_ptrs, k_mask[:, None] & n_mask[None, :], STREAM_RHS)

            if USE_IEEE_DOT:
                acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)

            lhs_ptrs += BK
            if TRANSPOSE_RHS:
                rhs_ptrs += BK
            else:
                rhs_ptrs += BK * N

    if ACT_ID != 0:
        acc = _apply_unary_act(acc, ACT_ID)

    out_val = acc.to(Out.dtype.element_ty)
    if EVEN_N:
        out_mask = m_mask[:, None]
    else:
        out_mask = m_mask[:, None] & n_mask[None, :]
    if USE_I32_OFFS:
        out_base = Out + row_start.to(tl.int64) * N
        out_offs = local_m[:, None] * N + offs_n[None, :]
        if HAS_EXISTING_OUT:
            ext_base = ExistingOut + row_start.to(tl.int64) * N
            ext = tl.load(ext_base + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
            out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
        tl.store(out_base + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")
    else:
        offs_m_i64 = (row_start + local_m).to(tl.int64)
        offs_n_i64 = offs_n.to(tl.int64)
        out_offs = offs_m_i64[:, None] * N + offs_n_i64[None, :]
        if HAS_EXISTING_OUT:
            ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
            out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
        tl.store(Out + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_fwd_gated_kernel(
    LHS,
    RHS,
    GroupStarts,
    GroupEnds,
    TileEnds,
    ExistingOut,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    N_OUT: tl.constexpr,
    N_RHS: tl.constexpr,
    G: tl.constexpr,
    LOG2_G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    CLAMP_M: tl.constexpr,
    STREAM_RHS: tl.constexpr,
    ACT_ID: tl.constexpr,
    ACT_LIMIT: tl.constexpr,
):
    """Fused dual-projection grouped GEMM with SwiGLU/GeGLU/clamped-SwiGLU epilogue."""
    pid = tl.program_id(0)
    if GROUP_SIZE_M == 1:
        m_tile_global = pid // NUM_PID_N
        pid_n = pid % NUM_PID_N
    else:
        num_pid_in_group = GROUP_SIZE_M * NUM_PID_N
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(NUM_PID_M - first_pid_m, GROUP_SIZE_M)
        pid_in_group = pid % num_pid_in_group
        m_tile_global = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

    active_tiles = tl.load(TileEnds + G - 1)
    if m_tile_global >= active_tiles:
        total_active_rows = tl.load(GroupEnds + G - 1)
        tail_tile_idx = m_tile_global - active_tiles
        row_start = total_active_rows + tail_tile_idx * BM
        if row_start >= M:
            return
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m = row_start + tl.arange(0, BM)
        if EVEN_N:
            out_mask = offs_m[:, None] < M
        else:
            out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N_OUT)
        out_offs = offs_m[:, None].to(tl.int64) * N_OUT + offs_n_i64[None, :]
        if HAS_EXISTING_OUT:
            ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0)
            tl.store(Out + out_offs, ext.to(Out.dtype.element_ty), mask=out_mask)
        else:
            tl.store(Out + out_offs, tl.zeros((BM, BN), dtype=Out.dtype.element_ty), mask=out_mask)
        return

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    n_mask = offs_n < N_OUT
    offs_n_i64 = offs_n.to(tl.int64)

    if G == 1:
        g = tl.zeros((), dtype=tl.int32)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), G - 1, dtype=tl.int32)
        for _ in tl.static_range(LOG2_G):
            mid = (lo + hi) >> 1
            end_mid = tl.load(TileEnds + mid)
            go_left = m_tile_global < end_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        g = lo

    prev_g = tl.maximum(g - 1, 0)
    tile_start_g = tl.where(g > 0, tl.load(TileEnds + prev_g), 0)
    group_start_g = tl.load(GroupStarts + g)
    group_end_g = tl.minimum(tl.load(GroupEnds + g), M)

    local_m_tile = m_tile_global - tile_start_g
    row_start = group_start_g + local_m_tile * BM
    offs_m = row_start + tl.arange(0, BM)
    m_mask = offs_m < group_end_g
    offs_m_i64 = offs_m.to(tl.int64)

    rhs_base = (g.to(tl.int64) * K) * N_RHS
    offs_k0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK).to(tl.int64)
    if CLAMP_M:
        offs_m_load_i64 = tl.minimum(offs_m, group_end_g - 1).to(tl.int64)
        lhs_ptrs = LHS + offs_m_load_i64[:, None] * K + offs_k0[None, :]
    else:
        lhs_ptrs = LHS + offs_m_i64[:, None] * K + offs_k0[None, :]

    if TRANSPOSE_RHS:
        if EVEN_N:
            offs_n_load_i64 = offs_n_i64
        else:
            offs_n_load_i64 = tl.minimum(offs_n, N_OUT - 1).to(tl.int64)
        offs_up_load_i64 = offs_n_load_i64 + N_OUT
        rhs_gate_ptrs = RHS + rhs_base + offs_n_load_i64[:, None] * K + offs_k0[None, :]
        rhs_up_ptrs = RHS + rhs_base + offs_up_load_i64[:, None] * K + offs_k0[None, :]
    else:
        offs_up_i64 = (offs_n + N_OUT).to(tl.int64)
        rhs_gate_ptrs = RHS + rhs_base + offs_k0[:, None] * N_RHS + offs_n_i64[None, :]
        rhs_up_ptrs = RHS + rhs_base + offs_k0[:, None] * N_RHS + offs_up_i64[None, :]

    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
    acc_up = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        if EVEN_K:
            if CLAMP_M:
                a = tl.load(lhs_ptrs)
            else:
                a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
            if TRANSPOSE_RHS:
                bg_t = _load_rhs_unmasked(rhs_gate_ptrs, STREAM_RHS)
                bu_t = _load_rhs_unmasked(rhs_up_ptrs, STREAM_RHS)
                bg = tl.trans(bg_t)
                bu = tl.trans(bu_t)
            else:
                if EVEN_N:
                    bg = _load_rhs_unmasked(rhs_gate_ptrs, STREAM_RHS)
                    bu = _load_rhs_unmasked(rhs_up_ptrs, STREAM_RHS)
                else:
                    bg = _load_rhs_masked(rhs_gate_ptrs, n_mask[None, :], STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, n_mask[None, :], STREAM_RHS)
        else:
            k_mask = (k_start + tl.arange(0, BK)) < K
            if CLAMP_M:
                a = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)
            else:
                a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            if TRANSPOSE_RHS:
                bg_t = _load_rhs_masked(rhs_gate_ptrs, k_mask[None, :], STREAM_RHS)
                bu_t = _load_rhs_masked(rhs_up_ptrs, k_mask[None, :], STREAM_RHS)
                bg = tl.trans(bg_t)
                bu = tl.trans(bu_t)
            else:
                if EVEN_N:
                    bg = _load_rhs_masked(rhs_gate_ptrs, k_mask[:, None], STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, k_mask[:, None], STREAM_RHS)
                else:
                    kn_mask = k_mask[:, None] & n_mask[None, :]
                    bg = _load_rhs_masked(rhs_gate_ptrs, kn_mask, STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, kn_mask, STREAM_RHS)

        if USE_IEEE_DOT:
            acc_gate = tl.dot(a, bg, acc_gate, input_precision="ieee", out_dtype=tl.float32)
            acc_up = tl.dot(a, bu, acc_up, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc_gate = tl.dot(a, bg, acc_gate, out_dtype=tl.float32)
            acc_up = tl.dot(a, bu, acc_up, out_dtype=tl.float32)

        lhs_ptrs += BK
        if TRANSPOSE_RHS:
            rhs_gate_ptrs += BK
            rhs_up_ptrs += BK
        else:
            rhs_gate_ptrs += BK * N_RHS
            rhs_up_ptrs += BK * N_RHS

    acc = _apply_gated_act(acc_gate, acc_up, ACT_ID, ACT_LIMIT)
    out_val = acc.to(Out.dtype.element_ty)
    if EVEN_N:
        out_mask = m_mask[:, None]
    else:
        out_mask = m_mask[:, None] & n_mask[None, :]
    out_offs = offs_m_i64[:, None] * N_OUT + offs_n_i64[None, :]
    if HAS_EXISTING_OUT:
        ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
        out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
    tl.store(Out + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_fwd_dual_gated_kernel(
    LHS,
    RHS_GATE,
    RHS_UP,
    GroupStarts,
    GroupEnds,
    TileEnds,
    ExistingOut,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    N_OUT: tl.constexpr,
    G: tl.constexpr,
    LOG2_G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    CLAMP_M: tl.constexpr,
    STREAM_RHS: tl.constexpr,
    ACT_ID: tl.constexpr,
    ACT_LIMIT: tl.constexpr,
):
    """Fused dual-RHS grouped GEMM reading ``LHS`` once over separate ``(RHS_GATE, RHS_UP)`` weights."""
    pid = tl.program_id(0)
    if GROUP_SIZE_M == 1:
        m_tile_global = pid // NUM_PID_N
        pid_n = pid % NUM_PID_N
    else:
        num_pid_in_group = GROUP_SIZE_M * NUM_PID_N
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(NUM_PID_M - first_pid_m, GROUP_SIZE_M)
        pid_in_group = pid % num_pid_in_group
        m_tile_global = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

    active_tiles = tl.load(TileEnds + G - 1)
    if m_tile_global >= active_tiles:
        total_active_rows = tl.load(GroupEnds + G - 1)
        tail_tile_idx = m_tile_global - active_tiles
        row_start = total_active_rows + tail_tile_idx * BM
        if row_start >= M:
            return
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m = row_start + tl.arange(0, BM)
        if EVEN_N:
            out_mask = offs_m[:, None] < M
        else:
            out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N_OUT)
        out_offs = offs_m[:, None].to(tl.int64) * N_OUT + offs_n_i64[None, :]
        if HAS_EXISTING_OUT:
            ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0)
            tl.store(Out + out_offs, ext.to(Out.dtype.element_ty), mask=out_mask)
        else:
            tl.store(Out + out_offs, tl.zeros((BM, BN), dtype=Out.dtype.element_ty), mask=out_mask)
        return

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    n_mask = offs_n < N_OUT
    offs_n_i64 = offs_n.to(tl.int64)

    if G == 1:
        g = tl.zeros((), dtype=tl.int32)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), G - 1, dtype=tl.int32)
        for _ in tl.static_range(LOG2_G):
            mid = (lo + hi) >> 1
            end_mid = tl.load(TileEnds + mid)
            go_left = m_tile_global < end_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        g = lo

    prev_g = tl.maximum(g - 1, 0)
    tile_start_g = tl.where(g > 0, tl.load(TileEnds + prev_g), 0)
    group_start_g = tl.load(GroupStarts + g)
    group_end_g = tl.minimum(tl.load(GroupEnds + g), M)

    local_m_tile = m_tile_global - tile_start_g
    row_start = group_start_g + local_m_tile * BM
    offs_m = row_start + tl.arange(0, BM)
    m_mask = offs_m < group_end_g
    offs_m_i64 = offs_m.to(tl.int64)

    rhs_base = (g.to(tl.int64) * K) * N_OUT
    offs_k0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK).to(tl.int64)
    if CLAMP_M:
        offs_m_load_i64 = tl.minimum(offs_m, group_end_g - 1).to(tl.int64)
        lhs_ptrs = LHS + offs_m_load_i64[:, None] * K + offs_k0[None, :]
    else:
        lhs_ptrs = LHS + offs_m_i64[:, None] * K + offs_k0[None, :]

    if TRANSPOSE_RHS:
        if EVEN_N:
            offs_n_load_i64 = offs_n_i64
        else:
            offs_n_load_i64 = tl.minimum(offs_n, N_OUT - 1).to(tl.int64)
        rhs_gate_ptrs = RHS_GATE + rhs_base + offs_n_load_i64[:, None] * K + offs_k0[None, :]
        rhs_up_ptrs = RHS_UP + rhs_base + offs_n_load_i64[:, None] * K + offs_k0[None, :]
    else:
        rhs_gate_ptrs = RHS_GATE + rhs_base + offs_k0[:, None] * N_OUT + offs_n_i64[None, :]
        rhs_up_ptrs = RHS_UP + rhs_base + offs_k0[:, None] * N_OUT + offs_n_i64[None, :]

    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
    acc_up = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        if EVEN_K:
            if CLAMP_M:
                a = tl.load(lhs_ptrs)
            else:
                a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
            if TRANSPOSE_RHS:
                bg_t = _load_rhs_unmasked(rhs_gate_ptrs, STREAM_RHS)
                bu_t = _load_rhs_unmasked(rhs_up_ptrs, STREAM_RHS)
                bg = tl.trans(bg_t)
                bu = tl.trans(bu_t)
            else:
                if EVEN_N:
                    bg = _load_rhs_unmasked(rhs_gate_ptrs, STREAM_RHS)
                    bu = _load_rhs_unmasked(rhs_up_ptrs, STREAM_RHS)
                else:
                    bg = _load_rhs_masked(rhs_gate_ptrs, n_mask[None, :], STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, n_mask[None, :], STREAM_RHS)
        else:
            k_mask = (k_start + tl.arange(0, BK)) < K
            if CLAMP_M:
                a = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)
            else:
                a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            if TRANSPOSE_RHS:
                bg_t = _load_rhs_masked(rhs_gate_ptrs, k_mask[None, :], STREAM_RHS)
                bu_t = _load_rhs_masked(rhs_up_ptrs, k_mask[None, :], STREAM_RHS)
                bg = tl.trans(bg_t)
                bu = tl.trans(bu_t)
            else:
                if EVEN_N:
                    bg = _load_rhs_masked(rhs_gate_ptrs, k_mask[:, None], STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, k_mask[:, None], STREAM_RHS)
                else:
                    kn_mask = k_mask[:, None] & n_mask[None, :]
                    bg = _load_rhs_masked(rhs_gate_ptrs, kn_mask, STREAM_RHS)
                    bu = _load_rhs_masked(rhs_up_ptrs, kn_mask, STREAM_RHS)

        if USE_IEEE_DOT:
            acc_gate = tl.dot(a, bg, acc_gate, input_precision="ieee", out_dtype=tl.float32)
            acc_up = tl.dot(a, bu, acc_up, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc_gate = tl.dot(a, bg, acc_gate, out_dtype=tl.float32)
            acc_up = tl.dot(a, bu, acc_up, out_dtype=tl.float32)

        lhs_ptrs += BK
        if TRANSPOSE_RHS:
            rhs_gate_ptrs += BK
            rhs_up_ptrs += BK
        else:
            rhs_gate_ptrs += BK * N_OUT
            rhs_up_ptrs += BK * N_OUT

    acc = _apply_gated_act(acc_gate, acc_up, ACT_ID, ACT_LIMIT)
    out_val = acc.to(Out.dtype.element_ty)
    if EVEN_N:
        out_mask = m_mask[:, None]
    else:
        out_mask = m_mask[:, None] & n_mask[None, :]
    out_offs = offs_m_i64[:, None] * N_OUT + offs_n_i64[None, :]
    if HAS_EXISTING_OUT:
        ext = tl.load(ExistingOut + out_offs, mask=out_mask, other=0.0).to(Out.dtype.element_ty)
        out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)
    tl.store(Out + out_offs, out_val, mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_fwd_splitk_kernel(
    LHS,
    RHS,
    GroupStarts,
    GroupEnds,
    TileEnds,
    Partials,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    LOG2_G: tl.constexpr,
    NUM_PID_M: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    TOTAL_K_TILES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Deterministic balanced Split-K grouped GEMM writing FP32 partials ``[SPLIT_K, M, N]``."""
    pid = tl.program_id(0)
    k_split = tl.program_id(1)

    if GROUP_SIZE_M == 1:
        m_tile_global = pid // NUM_PID_N
        pid_n = pid % NUM_PID_N
    else:
        num_pid_in_group = GROUP_SIZE_M * NUM_PID_N
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(NUM_PID_M - first_pid_m, GROUP_SIZE_M)
        pid_in_group = pid % num_pid_in_group
        m_tile_global = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

    split_base = (k_split.to(tl.int64) * M) * N
    active_tiles = tl.load(TileEnds + G - 1)
    if m_tile_global >= active_tiles:
        total_active_rows = tl.load(GroupEnds + G - 1)
        tail_tile_idx = m_tile_global - active_tiles
        row_start = total_active_rows + tail_tile_idx * BM
        if row_start >= M:
            return
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m = row_start + tl.arange(0, BM)
        if EVEN_N:
            out_mask = offs_m[:, None] < M
        else:
            out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        out_offs = split_base + offs_m[:, None].to(tl.int64) * N + offs_n_i64[None, :]
        tl.store(Partials + out_offs, tl.zeros((BM, BN), dtype=tl.float32), mask=out_mask)
        return

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    n_mask = offs_n < N
    offs_n_i64 = offs_n.to(tl.int64)

    if G == 1:
        g = tl.zeros((), dtype=tl.int32)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), G - 1, dtype=tl.int32)
        for _ in tl.static_range(LOG2_G):
            mid = (lo + hi) >> 1
            end_mid = tl.load(TileEnds + mid)
            go_left = m_tile_global < end_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        g = lo

    prev_g = tl.maximum(g - 1, 0)
    tile_start_g = tl.where(g > 0, tl.load(TileEnds + prev_g), 0)
    group_start_g = tl.load(GroupStarts + g)
    group_end_g = tl.minimum(tl.load(GroupEnds + g), M)

    local_m_tile = m_tile_global - tile_start_g
    row_start = group_start_g + local_m_tile * BM
    offs_m = row_start + tl.arange(0, BM)
    m_mask = offs_m < group_end_g
    offs_m_i64 = offs_m.to(tl.int64)

    base_k = TOTAL_K_TILES // SPLIT_K
    rem_k = TOTAL_K_TILES % SPLIT_K
    k_tile_start = k_split * base_k + tl.minimum(k_split, rem_k)
    k_tile_count = base_k + tl.where(k_split < rem_k, 1, 0)
    k_tile_end = k_tile_start + k_tile_count

    rhs_base = (g.to(tl.int64) * K) * N
    offs_k0 = tl.max_contiguous(tl.multiple_of(k_tile_start * BK + tl.arange(0, BK), BK), BK).to(tl.int64)
    lhs_ptrs = LHS + offs_m_i64[:, None] * K + offs_k0[None, :]
    if TRANSPOSE_RHS:
        if EVEN_N:
            rhs_ptrs = RHS + rhs_base + offs_n_i64[:, None] * K + offs_k0[None, :]
        else:
            offs_n_load_i64 = tl.minimum(offs_n, N - 1).to(tl.int64)
            rhs_ptrs = RHS + rhs_base + offs_n_load_i64[:, None] * K + offs_k0[None, :]
    else:
        rhs_ptrs = RHS + rhs_base + offs_k0[:, None] * N + offs_n_i64[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_tile in range(k_tile_start, k_tile_end):
        if EVEN_K:
            a = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
            if TRANSPOSE_RHS:
                b_t = _load_rhs_unmasked(rhs_ptrs, True)
                b = tl.trans(b_t)
            else:
                if EVEN_N:
                    b = _load_rhs_unmasked(rhs_ptrs, True)
                else:
                    b = _load_rhs_masked(rhs_ptrs, n_mask[None, :], True)
        else:
            k_mask = (k_tile * BK + tl.arange(0, BK)) < K
            a = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            if TRANSPOSE_RHS:
                b_t = _load_rhs_masked(rhs_ptrs, k_mask[None, :], True)
                b = tl.trans(b_t)
            else:
                if EVEN_N:
                    b = _load_rhs_masked(rhs_ptrs, k_mask[:, None], True)
                else:
                    b = _load_rhs_masked(rhs_ptrs, k_mask[:, None] & n_mask[None, :], True)

        if USE_IEEE_DOT:
            acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)

        lhs_ptrs += BK
        if TRANSPOSE_RHS:
            rhs_ptrs += BK
        else:
            rhs_ptrs += BK * N

    if EVEN_N:
        out_mask = m_mask[:, None]
    else:
        out_mask = m_mask[:, None] & n_mask[None, :]
    out_offs = split_base + offs_m_i64[:, None] * N + offs_n_i64[None, :]
    tl.store(Partials + out_offs, acc, mask=out_mask)


@triton.jit
def _grouped_matmul_fwd_gemv_splitk_kernel(
    LHS,
    RHS,
    GroupEnds,
    Partials,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    LOG2_G: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    TOTAL_K_TILES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Zero-padding row-indexed Split-K GEMV writing FP32 partials ``[SPLIT_K, M, N]``."""
    pid = tl.program_id(0)
    k_split = tl.program_id(1)

    row_id = pid // NUM_PID_N
    pid_n = pid % NUM_PID_N

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    n_mask = offs_n < N
    offs_n_i64 = offs_n.to(tl.int64)
    row_i64 = row_id.to(tl.int64)
    split_base = (k_split.to(tl.int64) * M) * N
    out_offs = split_base + row_i64 * N + offs_n_i64

    total_active_rows = tl.load(GroupEnds + G - 1)
    if row_id >= total_active_rows:
        zeros = tl.zeros((BN,), dtype=tl.float32)
        if EVEN_N:
            tl.store(Partials + out_offs, zeros)
        else:
            tl.store(Partials + out_offs, zeros, mask=n_mask)
        return

    # Find unique active group g with GroupStarts[g] <= row_id < GroupEnds[g].
    if G == 1:
        g = tl.zeros((), dtype=tl.int32)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), G - 1, dtype=tl.int32)
        for _ in tl.static_range(LOG2_G):
            mid = (lo + hi) >> 1
            end_mid = tl.load(GroupEnds + mid)
            go_left = row_id < end_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        g = lo

    base_k = TOTAL_K_TILES // SPLIT_K
    rem_k = TOTAL_K_TILES % SPLIT_K
    k_tile_start = k_split * base_k + tl.minimum(k_split, rem_k)
    k_tile_count = base_k + tl.where(k_split < rem_k, 1, 0)
    k_tile_end = k_tile_start + k_tile_count

    rhs_base = (g.to(tl.int64) * K) * N
    offs_k0 = tl.max_contiguous(tl.multiple_of(k_tile_start * BK + tl.arange(0, BK), BK), BK).to(tl.int64)
    lhs_ptrs = LHS + row_i64 * K + offs_k0
    if TRANSPOSE_RHS:
        rhs_ptrs = RHS + rhs_base + offs_n_i64[:, None] * K + offs_k0[None, :]
    else:
        rhs_ptrs = RHS + rhs_base + offs_k0[:, None] * N + offs_n_i64[None, :]

    if TRANSPOSE_RHS:
        acc_2d = tl.zeros((BN, BK), dtype=tl.float32)
    else:
        acc_2d = tl.zeros((BK, BN), dtype=tl.float32)

    for k_tile in range(k_tile_start, k_tile_end):
        if EVEN_K:
            a = tl.load(lhs_ptrs)
            if TRANSPOSE_RHS:
                if EVEN_N:
                    b_t = _load_rhs_unmasked(rhs_ptrs, True)
                else:
                    b_t = _load_rhs_masked(rhs_ptrs, n_mask[:, None], True)
                acc_2d += b_t.to(tl.float32) * a.to(tl.float32)[None, :]
            else:
                if EVEN_N:
                    b = _load_rhs_unmasked(rhs_ptrs, True)
                else:
                    b = _load_rhs_masked(rhs_ptrs, n_mask[None, :], True)
                acc_2d += a.to(tl.float32)[:, None] * b.to(tl.float32)
        else:
            k_mask = (k_tile * BK + tl.arange(0, BK)) < K
            a = tl.load(lhs_ptrs, mask=k_mask, other=0.0)
            if TRANSPOSE_RHS:
                if EVEN_N:
                    b_t = _load_rhs_masked(rhs_ptrs, k_mask[None, :], True)
                else:
                    b_t = _load_rhs_masked(rhs_ptrs, n_mask[:, None] & k_mask[None, :], True)
                acc_2d += b_t.to(tl.float32) * a.to(tl.float32)[None, :]
            else:
                if EVEN_N:
                    b = _load_rhs_masked(rhs_ptrs, k_mask[:, None], True)
                else:
                    b = _load_rhs_masked(rhs_ptrs, k_mask[:, None] & n_mask[None, :], True)
                acc_2d += a.to(tl.float32)[:, None] * b.to(tl.float32)

        lhs_ptrs += BK
        if TRANSPOSE_RHS:
            rhs_ptrs += BK
        else:
            rhs_ptrs += BK * N

    if TRANSPOSE_RHS:
        acc = tl.sum(acc_2d, axis=1)
    else:
        acc = tl.sum(acc_2d, axis=0)

    if EVEN_N:
        tl.store(Partials + out_offs, acc)
    else:
        tl.store(Partials + out_offs, acc, mask=n_mask)


@triton.jit
def _grouped_matmul_splitk_reduce_kernel(
    Partials,
    ExistingOut,
    Out,
    M: tl.constexpr,
    N_OUT: tl.constexpr,
    N_RHS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN_RED: tl.constexpr,
    IS_GATED: tl.constexpr,
    HAS_EXISTING_OUT: tl.constexpr,
    EVEN_N: tl.constexpr,
    ACT_ID: tl.constexpr,
    ACT_LIMIT: tl.constexpr,
):
    """Fused Split-K FP32 reduction, optional activation, and ``existing_out`` epilogue."""
    row_i64 = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN_RED + tl.arange(0, BN_RED), BN_RED), BN_RED)
    n_mask = offs_n < N_OUT
    offs_n_i64 = offs_n.to(tl.int64)

    if IS_GATED:
        acc_gate = tl.zeros((BN_RED,), dtype=tl.float32)
        acc_up = tl.zeros((BN_RED,), dtype=tl.float32)
        gate_base = Partials + row_i64 * N_RHS + offs_n_i64
        up_base = gate_base + N_OUT
        for s in tl.static_range(SPLIT_K):
            split_off = s * M * N_RHS
            if EVEN_N:
                acc_gate += tl.load(gate_base + split_off)
                acc_up += tl.load(up_base + split_off)
            else:
                acc_gate += tl.load(gate_base + split_off, mask=n_mask, other=0.0)
                acc_up += tl.load(up_base + split_off, mask=n_mask, other=0.0)
        acc = _apply_gated_act(acc_gate, acc_up, ACT_ID, ACT_LIMIT)
    else:
        acc = tl.zeros((BN_RED,), dtype=tl.float32)
        base_ptr = Partials + row_i64 * N_RHS + offs_n_i64
        for s in tl.static_range(SPLIT_K):
            split_off = s * M * N_RHS
            if EVEN_N:
                acc += tl.load(base_ptr + split_off)
            else:
                acc += tl.load(base_ptr + split_off, mask=n_mask, other=0.0)
        if ACT_ID != 0:
            acc = _apply_unary_act(acc, ACT_ID)

    out_val = acc.to(Out.dtype.element_ty)
    out_offs = row_i64 * N_OUT + offs_n_i64
    if HAS_EXISTING_OUT:
        if EVEN_N:
            ext = tl.load(ExistingOut + out_offs).to(Out.dtype.element_ty)
        else:
            ext = tl.load(ExistingOut + out_offs, mask=n_mask, other=0.0).to(Out.dtype.element_ty)
        out_val = (out_val.to(tl.float32) + ext.to(tl.float32)).to(Out.dtype.element_ty)

    if EVEN_N:
        tl.store(Out + out_offs, out_val)
    else:
        tl.store(Out + out_offs, out_val, mask=n_mask)


def _launch_splitk_reduce(
    partials: jax.Array,
    existing_out: jax.Array | None,
    *,
    m: int,
    n_out: int,
    n_rhs: int,
    split_k: int,
    out_dtype: jnp.dtype,
    is_gated: bool,
    act_id: int,
    act_limit: float | None = None,
) -> jax.Array:
    """Launch the fused Split-K reduction, activation, and ``existing_out`` epilogue kernel."""
    return triton_call(
        partials,
        existing_out,
        kernel=_grouped_matmul_splitk_reduce_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
        grid=(m, cdiv(n_out, _SPLITK_REDUCE_BN)),
        name="ejkernel::triton::grouped_matmul_splitk_reduce",
        num_warps=4,
        num_stages=1,
        M=m,
        N_OUT=n_out,
        N_RHS=n_rhs,
        SPLIT_K=split_k,
        BN_RED=_SPLITK_REDUCE_BN,
        IS_GATED=bool(is_gated),
        HAS_EXISTING_OUT=existing_out is not None,
        EVEN_N=(n_out % _SPLITK_REDUCE_BN) == 0,
        ACT_ID=act_id,
        ACT_LIMIT=float(act_limit) if act_limit is not None else 0.0,
    )


def _grouped_matmul_triton_fwd_impl(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type: Any,
    tiling: tuple[int, int, int] | None,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    fuse_act: str | None = None,
    return_bounds: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """Internal forward launcher optionally returning ``(group_starts, group_ends)`` for backward reuse."""
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n_rhs = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    out_dtype = jnp.dtype(preferred_element_type)

    canonical_act, act_id, is_gated, act_limit = _parse_fuse_act(fuse_act)
    if is_gated and (n_rhs % 2) != 0:
        raise ValueError(f"Gated fuse_act={canonical_act!r} requires even RHS output dim, got n={n_rhs}.")
    n_out = n_rhs // 2 if is_gated else n_rhs

    avg_rows = m / max(num_groups, 1)
    if m <= 32 and avg_rows <= 1.0 and not use_ieee_dot:
        bn_gemv, bk_gemv, warps_gemv, stages_gemv = _select_gemv_tile(k, n_rhs, lhs.dtype)
        split_k_gemv = _select_fwd_split_k(m, k, n_rhs, num_groups, 1, bn_gemv, bk_gemv, is_gemv=True)
        if split_k_gemv > 1:
            group_starts, group_ends, _ = _compute_group_schedule(group_sizes, num_groups, m, 1, group_offset)
            num_pid_n = cdiv(n_rhs, bn_gemv)
            log2_g = (num_groups - 1).bit_length()
            total_k_tiles = cdiv(k, bk_gemv)

            partials = triton_call(
                lhs,
                rhs,
                group_ends,
                kernel=_grouped_matmul_fwd_gemv_splitk_kernel,
                out_shape=jax.ShapeDtypeStruct((split_k_gemv, m, n_rhs), jnp.float32),
                grid=(m * num_pid_n, split_k_gemv),
                name="ejkernel::triton::grouped_matmul_fwd_gemv_splitk",
                num_warps=warps_gemv,
                num_stages=stages_gemv,
                M=m,
                K=k,
                N=n_rhs,
                G=num_groups,
                LOG2_G=log2_g,
                NUM_PID_N=num_pid_n,
                TOTAL_K_TILES=total_k_tiles,
                SPLIT_K=split_k_gemv,
                BN=bn_gemv,
                BK=bk_gemv,
                TRANSPOSE_RHS=bool(transpose_rhs),
                EVEN_K=(k % bk_gemv) == 0,
                EVEN_N=(n_rhs % bn_gemv) == 0,
            )
            out = _launch_splitk_reduce(
                partials,
                existing_out,
                m=m,
                n_out=n_out,
                n_rhs=n_rhs,
                split_k=split_k_gemv,
                out_dtype=out_dtype,
                is_gated=is_gated,
                act_id=act_id,
                act_limit=act_limit,
            )
            return (out, group_starts, group_ends) if return_bounds else out

    # Check if tiny-batch decode benefits from deterministic Split-K on the full RHS width.
    bm_sk, bn_sk, bk_sk, warps_sk, stages_sk = _select_fwd_tile(
        m, k, n_rhs, num_groups, lhs.dtype, tiling, is_gated=False
    )
    split_k = _select_fwd_split_k(m, k, n_rhs, num_groups, bm_sk, bn_sk, bk_sk)

    if split_k > 1:
        group_starts, group_ends, tile_ends = _compute_group_schedule(group_sizes, num_groups, m, bm_sk, group_offset)
        num_pid_m = _max_m_tiles(m, bm_sk, num_groups)
        num_pid_n = cdiv(n_rhs, bn_sk)
        log2_g = (num_groups - 1).bit_length()
        total_k_tiles = cdiv(k, bk_sk)

        partials = triton_call(
            lhs,
            rhs,
            group_starts,
            group_ends,
            tile_ends,
            kernel=_grouped_matmul_fwd_splitk_kernel,
            out_shape=jax.ShapeDtypeStruct((split_k, m, n_rhs), jnp.float32),
            grid=(num_pid_m * num_pid_n, split_k),
            name="ejkernel::triton::grouped_matmul_fwd_splitk",
            num_warps=warps_sk,
            num_stages=stages_sk,
            M=m,
            K=k,
            N=n_rhs,
            G=num_groups,
            LOG2_G=log2_g,
            NUM_PID_M=num_pid_m,
            NUM_PID_N=num_pid_n,
            TOTAL_K_TILES=total_k_tiles,
            SPLIT_K=split_k,
            BM=bm_sk,
            BN=bn_sk,
            BK=bk_sk,
            GROUP_SIZE_M=1,
            TRANSPOSE_RHS=bool(transpose_rhs),
            USE_IEEE_DOT=bool(use_ieee_dot),
            EVEN_K=(k % bk_sk) == 0,
            EVEN_N=(n_rhs % bn_sk) == 0,
        )
        out = _launch_splitk_reduce(
            partials,
            existing_out,
            m=m,
            n_out=n_out,
            n_rhs=n_rhs,
            split_k=split_k,
            out_dtype=out_dtype,
            is_gated=is_gated,
            act_id=act_id,
            act_limit=act_limit,
        )
        return (out, group_starts, group_ends) if return_bounds else out

    if m <= 2048:
        # Only stream-evict RHS when M <= 256 guarantees single-tile-per-expert routing;
        # for B=64..128 decode (256 < M <= 2048), keep L2 caching + 4-tile M-grouping
        # so multi-tile skewed hot experts reuse W[g] in B300's 126 MiB L2 cache.
        stream_rhs = (m <= 256) and (avg_rows <= 8.0)
        group_size_m = 1 if (m <= 256 and avg_rows <= 8.0) else (4 if avg_rows <= 8.0 else _GROUP_SIZE_M)
    else:
        stream_rhs = avg_rows <= 16.0
        group_size_m = 1 if avg_rows <= 8.0 else _GROUP_SIZE_M

    if is_gated:
        bm, bn, bk, num_warps, num_stages = _select_fwd_tile(m, k, n_out, num_groups, lhs.dtype, tiling, is_gated=True)
        group_starts, group_ends, tile_ends = _compute_group_schedule(group_sizes, num_groups, m, bm, group_offset)
        num_pid_m = _max_m_tiles(m, bm, num_groups)
        num_pid_n = cdiv(n_out, bn)
        log2_g = (num_groups - 1).bit_length()
        clamp_m = bm >= 64 and avg_rows >= bm

        out = triton_call(
            lhs,
            rhs,
            group_starts,
            group_ends,
            tile_ends,
            existing_out,
            kernel=_grouped_matmul_fwd_gated_kernel,
            out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
            grid=(num_pid_m * num_pid_n,),
            name="ejkernel::triton::grouped_matmul_fwd_gated",
            num_warps=num_warps,
            num_stages=num_stages,
            M=m,
            K=k,
            N_OUT=n_out,
            N_RHS=n_rhs,
            G=num_groups,
            LOG2_G=log2_g,
            NUM_PID_M=num_pid_m,
            NUM_PID_N=num_pid_n,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_SIZE_M=group_size_m,
            TRANSPOSE_RHS=bool(transpose_rhs),
            HAS_EXISTING_OUT=existing_out is not None,
            USE_IEEE_DOT=bool(use_ieee_dot),
            EVEN_K=(k % bk) == 0,
            EVEN_N=(n_out % bn) == 0,
            CLAMP_M=bool(clamp_m),
            STREAM_RHS=bool(stream_rhs),
            ACT_ID=act_id,
            ACT_LIMIT=float(act_limit) if act_limit is not None else 0.0,
        )
        return (out, group_starts, group_ends) if return_bounds else out

    bm, bn, bk, num_warps, num_stages = bm_sk, bn_sk, bk_sk, warps_sk, stages_sk
    group_starts, group_ends, tile_ends = _compute_group_schedule(group_sizes, num_groups, m, bm, group_offset)

    num_pid_m = _max_m_tiles(m, bm, num_groups)
    num_pid_n = cdiv(n_out, bn)
    clamp_m = bm >= 64 and avg_rows >= bm

    # Persistent SM-count kernel for compute-bound large-M prefill/training (m >= 4096, avg_rows >= 64).
    # Small-M decode (m < 4096) stays on the dedicated low-latency non-persistent / Split-K paths above.
    num_sms = _get_num_sms()
    max_total_tiles = num_pid_m * num_pid_n
    if (
        m >= 4096
        and avg_rows >= 64.0
        and max_total_tiles >= 2 * num_sms
        and (k * n_out) < (1 << 30)
        and (bm * max(k, n_out)) < (1 << 30)
    ):
        tile_group, tile_row_start, tile_row_end = _expand_persistent_tile_table(
            group_starts,
            group_ends,
            tile_ends,
            num_groups=num_groups,
            m=m,
            bm=bm,
            num_pid_m=num_pid_m,
        )
        itemsize = jnp.dtype(lhs.dtype).itemsize
        persistent_ctas = _select_persistent_ctas(bm, bn, bk, itemsize, num_stages, max_total_tiles)
        k_tiles = cdiv(k, bk)
        if _can_use_fwd_tma(
            m,
            k,
            n_out,
            num_groups,
            itemsize,
            bm,
            bn,
            bk,
            transpose_rhs=bool(transpose_rhs),
            has_existing_out=existing_out is not None,
            use_ieee_dot=bool(use_ieee_dot),
        ):
            out = triton_call(
                lhs,
                rhs,
                group_ends,
                tile_ends,
                tile_group,
                tile_row_start,
                tile_row_end,
                existing_out,
                kernel=_grouped_matmul_fwd_tma_persistent_kernel,
                out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
                grid=(persistent_ctas,),
                name="ejkernel::triton::grouped_matmul_fwd_tma_persistent",
                num_warps=num_warps,
                num_stages=num_stages,
                M=m,
                K=k,
                N=n_out,
                G=num_groups,
                NUM_PID_M=num_pid_m,
                NUM_PID_N=num_pid_n,
                NUM_SMS=persistent_ctas,
                K_TILES=k_tiles,
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP_SIZE_M=group_size_m,
                TRANSPOSE_RHS=bool(transpose_rhs),
                HAS_EXISTING_OUT=existing_out is not None,
                EVEN_N=(n_out % bn) == 0,
                ACT_ID=act_id,
                FLATTEN_LOOP=True,
                WARP_SPECIALIZE=True,
                INNER_WARP_SPECIALIZE=False,
            )
            return (out, group_starts, group_ends) if return_bounds else out

        # NOTE: On Blackwell SM100/SM103 non-TMA cp.async kernels, flatten=True
        # disables Triton's inner K-loop software pipeliner (measured 29.74 ms /
        # 264 TF vs 7.10 ms / 1,105 TF on persistent drhs without flatten=True).
        flatten_loop = False
        out = triton_call(
            lhs,
            rhs,
            group_ends,
            tile_ends,
            tile_group,
            tile_row_start,
            tile_row_end,
            existing_out,
            kernel=_grouped_matmul_fwd_persistent_kernel,
            out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
            grid=(persistent_ctas,),
            name="ejkernel::triton::grouped_matmul_fwd_persistent",
            num_warps=num_warps,
            num_stages=num_stages,
            M=m,
            K=k,
            N=n_out,
            G=num_groups,
            NUM_PID_M=num_pid_m,
            NUM_PID_N=num_pid_n,
            NUM_SMS=persistent_ctas,
            K_TILES=k_tiles,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_SIZE_M=group_size_m,
            TRANSPOSE_RHS=bool(transpose_rhs),
            HAS_EXISTING_OUT=existing_out is not None,
            USE_IEEE_DOT=bool(use_ieee_dot),
            EVEN_K=(k % bk) == 0,
            EVEN_N=(n_out % bn) == 0,
            CLAMP_M=bool(clamp_m),
            ACT_ID=act_id,
            FLATTEN_LOOP=bool(flatten_loop),
        )
        return (out, group_starts, group_ends) if return_bounds else out

    log2_g = (num_groups - 1).bit_length()
    k_tiles = cdiv(k, bk)
    use_i32_offs = (k * n_out) < (1 << 30) and (bm * max(k, n_out)) < (1 << 30) and (bk * n_out) < (1 << 30)
    out = triton_call(
        lhs,
        rhs,
        group_starts,
        group_ends,
        tile_ends,
        existing_out,
        kernel=_grouped_matmul_fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
        grid=(max_total_tiles,),
        name="ejkernel::triton::grouped_matmul_fwd",
        num_warps=num_warps,
        num_stages=num_stages,
        M=m,
        K=k,
        N=n_out,
        G=num_groups,
        LOG2_G=log2_g,
        NUM_PID_M=num_pid_m,
        NUM_PID_N=num_pid_n,
        K_TILES=k_tiles,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_SIZE_M=group_size_m,
        TRANSPOSE_RHS=bool(transpose_rhs),
        HAS_EXISTING_OUT=existing_out is not None,
        USE_IEEE_DOT=bool(use_ieee_dot),
        EVEN_K=(k % bk) == 0,
        EVEN_N=(n_out % bn) == 0,
        CLAMP_M=bool(clamp_m),
        STREAM_RHS=bool(stream_rhs),
        USE_I32_OFFS=bool(use_i32_offs),
        ACT_ID=act_id,
    )
    return (out, group_starts, group_ends) if return_bounds else out


@jax.named_scope("ejk_grouped_matmul")
def grouped_matmul_triton_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type: Any,
    tiling: tuple[int, int, int] | None,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    fuse_act: str | None = None,
) -> jax.Array:
    """Launch the tile-scheduled Triton forward kernel for grouped matmul."""
    out = _grouped_matmul_triton_fwd_impl(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=preferred_element_type,
        tiling=tiling,
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=transpose_rhs,
        use_ieee_dot=use_ieee_dot,
        fuse_act=fuse_act,
        return_bounds=False,
    )
    return out  # type: ignore[return-value]


def grouped_matmul_dual_gated_triton_fwd(
    lhs: jax.Array,
    rhs_gate: jax.Array,
    rhs_up: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type: Any = None,
    tiling: tuple[int, int, int] | None = None,
    group_offset: jax.Array | None = None,
    existing_out: jax.Array | None = None,
    transpose_rhs: bool = False,
    use_ieee_dot: bool = False,
    fuse_act: str = "swiglu",
    act_limit: float | None = None,
) -> jax.Array:
    """Launch fused dual-RHS gated grouped matmul over separate ``(rhs_gate, rhs_up)`` weights.

    Reads ``lhs`` once per ``(BM, BN)`` tile, accumulates both gate and up
    projections in FP32 via Tensor Cores using 64-bit expert base pointers
    (supporting ``>= 2B``-element weight stacks without weight concatenation),
    and applies ``swiglu``, ``geglu``, or ``clamped_swiglu`` in registers.
    """
    act_spec = (
        f"clamped_swiglu:{float(act_limit)!r}"
        if str(fuse_act).strip().lower() == "clamped_swiglu" and act_limit is not None
        else str(fuse_act)
    )
    _, act_id, is_gated, resolved_limit = _parse_fuse_act(act_spec)
    if not is_gated:
        raise ValueError(f"grouped_matmul_dual_gated_triton_fwd requires a gated fuse_act, got {fuse_act!r}.")
    if tuple(rhs_gate.shape) != tuple(rhs_up.shape):
        raise ValueError(f"rhs_gate and rhs_up must match shape, got {rhs_gate.shape} vs {rhs_up.shape}.")
    if lhs.dtype not in _SUPPORTED_DTYPES or rhs_gate.dtype != lhs.dtype or rhs_up.dtype != lhs.dtype:
        raise ValueError(
            f"Unsupported dtypes for dual-gated Triton grouped_matmul: "
            f"lhs={lhs.dtype}, rhs_gate={rhs_gate.dtype}, rhs_up={rhs_up.dtype}."
        )
    out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs_gate.shape[0])
    n_out = int(rhs_gate.shape[1] if transpose_rhs else rhs_gate.shape[2])
    if m == 0:
        return jnp.empty((0, n_out), dtype=out_dtype)

    avg_rows = m / max(num_groups, 1)
    if m <= 2048:
        stream_rhs = (m <= 256) and (avg_rows <= 8.0)
        group_size_m = 1 if (m <= 256 and avg_rows <= 8.0) else (4 if avg_rows <= 8.0 else _GROUP_SIZE_M)
    else:
        stream_rhs = avg_rows <= 16.0
        group_size_m = 1 if avg_rows <= 8.0 else _GROUP_SIZE_M

    bm, bn, bk, num_warps, num_stages = _select_fwd_tile(m, k, n_out, num_groups, lhs.dtype, tiling, is_gated=True)
    gs_i32 = jnp.asarray(group_sizes, dtype=jnp.int32)
    go_i32 = None if group_offset is None else jnp.asarray(group_offset, dtype=jnp.int32)
    group_starts, group_ends, tile_ends = _compute_group_schedule(gs_i32, num_groups, m, bm, go_i32)
    num_pid_m = _max_m_tiles(m, bm, num_groups)
    num_pid_n = cdiv(n_out, bn)
    log2_g = (num_groups - 1).bit_length()
    clamp_m = bm >= 64 and avg_rows >= bm

    return triton_call(
        lhs,
        rhs_gate,
        rhs_up,
        group_starts,
        group_ends,
        tile_ends,
        existing_out,
        kernel=_grouped_matmul_fwd_dual_gated_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n_out), out_dtype),
        grid=(num_pid_m * num_pid_n,),
        name="ejkernel::triton::grouped_matmul_fwd_dual_gated",
        num_warps=num_warps,
        num_stages=num_stages,
        M=m,
        K=k,
        N_OUT=n_out,
        G=num_groups,
        LOG2_G=log2_g,
        NUM_PID_M=num_pid_m,
        NUM_PID_N=num_pid_n,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_SIZE_M=group_size_m,
        TRANSPOSE_RHS=bool(transpose_rhs),
        HAS_EXISTING_OUT=existing_out is not None,
        USE_IEEE_DOT=bool(use_ieee_dot),
        EVEN_K=(k % bk) == 0,
        EVEN_N=(n_out % bn) == 0,
        CLAMP_M=bool(clamp_m),
        STREAM_RHS=bool(stream_rhs),
        ACT_ID=act_id,
        ACT_LIMIT=float(resolved_limit) if resolved_limit is not None else 0.0,
    )


__all__ = (
    "_SMEM_BUDGET_BYTES",
    "_SUPPORTED_DTYPES",
    "_apply_fuse_act_jax",
    "_can_use_fwd_tma",
    "_compute_group_bounds",
    "_compute_group_schedule",
    "_estimate_active_m_tiles",
    "_expand_persistent_tile_table",
    "_get_compute_capability",
    "_get_num_sms",
    "_get_physical_smem_bytes",
    "_get_smem_budget_bytes",
    "_grouped_matmul_expand_tiles_kernel",
    "_grouped_matmul_fwd_dual_gated_kernel",
    "_grouped_matmul_fwd_gated_kernel",
    "_grouped_matmul_fwd_gemv_splitk_kernel",
    "_grouped_matmul_fwd_kernel",
    "_grouped_matmul_fwd_persistent_kernel",
    "_grouped_matmul_fwd_splitk_kernel",
    "_grouped_matmul_fwd_tma_persistent_kernel",
    "_grouped_matmul_schedule_kernel",
    "_grouped_matmul_splitk_reduce_kernel",
    "_grouped_matmul_triton_fwd_impl",
    "_has_blackwell_tma_runtime",
    "_max_m_tiles",
    "_normalize_fuse_act",
    "_parse_fuse_act",
    "_resolve_tiling_hint",
    "_select_fwd_split_k",
    "_select_fwd_tile",
    "_select_gemv_tile",
    "_select_persistent_ctas",
    "_use_ieee_dot",
    "grouped_matmul_dual_gated_triton_fwd",
    "grouped_matmul_triton_fwd",
)
