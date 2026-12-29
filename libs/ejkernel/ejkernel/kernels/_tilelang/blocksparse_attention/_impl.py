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

"""JAX TVM-FFI orchestration for native BHTD TileLang Splash / block-sparse attention.

All kernels operate directly on public ``(B, H, N, D)`` tensors with zero
layout transposes:

* **Blackwell SM100/SM103 TMEM + ``tcgen05`` path**
  (:func:`_blocksparse_sm100_tmem_core`): selected automatically on datacenter
  Blackwell GPUs (``100 <= cc < 120``) for ``bf16``/``fp16`` with
  ``(D_qk, D_v)`` in ``{64, 128} x {64, 128}``, ``(192, 64)``,
  ``(192, 128)`` (Kimi-K3 / DeepSeek-V3 MLA), or ``(256, 256)`` when no dense
  4D ``bias`` or ``attention_mask`` is active. Handles both analytical
  causal/sliding-window skipping (zero metadata launch) and packed-segment /
  custom-position / ``qkv_layouts`` / ``logits_soft_cap`` / ``softmax_aux`` via
  lightweight GPU ``BlockBounds`` + interior unmasked fast paths.
* **General block-sparse CSR path** (:func:`_blocksparse_sparse_core`):
  handles SM80/SM90 GPUs, ``float32``, arbitrary ``head_dim_qk != head_dim_v``
  (including non-power-of-two and non-16-multiple dims), dense
  ``attention_mask`` (with full hole-skipping CSR), and additive ``bias``.
"""

from __future__ import annotations

import functools
import inspect
import math
import threading

import jax
import jax.numpy as jnp
import numpy as np

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._sinks import reduce_sinks_to_per_head
from ._kernel import (
    make_bs_block_stats_prim_func,
    make_bs_build_dkv_csr_prim_func,
    make_bs_build_fwd_csr_prim_func,
    make_bs_bwd_dkv_gqa_sm100_tmem_prim_func,
    make_bs_bwd_dkv_sparse_prim_func,
    make_bs_bwd_dq_sm100_tmem_prim_func,
    make_bs_bwd_dq_sparse_prim_func,
    make_bs_bwd_dsink_prim_func,
    make_bs_bwd_fused_qstat_mla_sm100_tmem_prim_func,
    make_bs_bwd_preprocess_prim_func,
    make_bs_bwd_reduce_dkdv_prim_func,
    make_bs_bwd_scale_cast_dkv_prim_func,
    make_bs_bwd_zero_dkv_prim_func,
    make_bs_fwd_sm100_tmem_prim_func,
    make_bs_fwd_sparse_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}

_STATS_FFI_CACHE: dict[tuple, callable] = {}
_FWD_CSR_FFI_CACHE: dict[tuple, callable] = {}
_DKV_CSR_FFI_CACHE: dict[tuple, callable] = {}
_PRE_FFI_CACHE: dict[tuple, callable] = {}
_DSINK_FFI_CACHE: dict[tuple, callable] = {}
_REDUCE_DKDV_FFI_CACHE: dict[tuple, callable] = {}
_FWD_SM100_FFI_CACHE: dict[tuple, callable] = {}
_DQ_SM100_FFI_CACHE: dict[tuple, callable] = {}
_DKV_SM100_FFI_CACHE: dict[tuple, callable] = {}
_FUSED_QSTAT_MLA_SM100_FFI_CACHE: dict[tuple, callable] = {}
_ZERO_DKV_FFI_CACHE: dict[tuple, callable] = {}
_SCALE_CAST_DKV_FFI_CACHE: dict[tuple, callable] = {}
_FWD_SPARSE_FFI_CACHE: dict[tuple, callable] = {}
_DQ_SPARSE_FFI_CACHE: dict[tuple, callable] = {}
_DKV_SPARSE_FFI_CACHE: dict[tuple, callable] = {}
_CACHE_LOCK = threading.Lock()

_SMEM_BUDGET_SM100_TMEM_BYTES: int = 208 * 1024
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES: int = 216 * 1024
_SMEM_BUDGET_AMPERE_BYTES: int = 156 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES: int = 96 * 1024
_MIN_DKDV_CTAS_NOSPLIT: int = 256
_MIN_DKDV_CTAS_NOSPLIT_SM100: int = 512
_SM100_SUPPORTED_HEAD_DIM_PAIRS = frozenset(
    {
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (192, 64),
        (192, 128),
        (256, 256),
    }
)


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


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture."""
    cc_int = _get_gpu_compute_capability()
    if cc_int is None or cc_int >= 90:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int == 80:
        return _SMEM_BUDGET_AMPERE_BYTES
    return _SMEM_BUDGET_SMALL_GPU_BYTES


def _pass_configs_for_dtype(dtype) -> dict[str, bool] | None:
    """Enable TileLang fast-math (SFU ``ex2.approx.ftz.f32``) for fp16/bf16."""
    if jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return _FAST_MATH_PASS_CONFIGS
    return None


def _pad16(dim: int) -> int:
    return max(16, ((int(dim) + 15) // 16) * 16)


def _clamp_sm100_tmem_stages(
    block_m: int,
    block_n: int,
    head_dim_qk: int,
    head_dim_v: int,
    num_stages: int,
    *,
    kind: str,
) -> int:
    """Clamp SM100 TMEM pipeline depth so CTA SMEM stays within 208 KiB."""
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        if kind == "fwd":
            smem = (block_m * head_dim_qk + stages * block_n * (head_dim_qk + head_dim_v) + block_m * block_n) * 2
        elif kind == "dq":
            smem = (
                block_m * (head_dim_qk + head_dim_v) + stages * block_n * (head_dim_qk + head_dim_v) + block_m * block_n
            ) * 2
        elif head_dim_qk == 256 and head_dim_v == 256:
            smem = (
                block_n * (head_dim_qk + head_dim_v) + stages * block_m * (head_dim_qk + head_dim_v) + block_m * block_n
            ) * 2
        else:
            smem = (
                block_n * (head_dim_qk + head_dim_v)
                + stages * block_m * (head_dim_qk + head_dim_v)
                + 2 * block_m * block_n
            ) * 2 + 8 * stages * block_m
        if smem <= _SMEM_BUDGET_SM100_TMEM_BYTES:
            break
        stages -= 1
    return stages


def _fit_sparse_tile_to_smem(
    block_m: int,
    block_n: int,
    head_dim_qk: int,
    head_dim_v: int,
    dtype,
    *,
    kind: str,
) -> tuple[int, int]:
    """Shrink ``(block_m, block_n)`` so the general CSR kernel fits in CTA SMEM."""
    eb = int(jnp.dtype(dtype).itemsize)
    dqk = _pad16(head_dim_qk)
    dv = _pad16(head_dim_v)
    budget = _get_smem_budget_bytes()
    bm, bn = min(128, max(16, int(block_m))), min(128, max(16, int(block_n)))

    def _smem_bytes(m_val: int, n_val: int) -> int:
        if kind == "fwd":
            return (m_val * dqk + n_val * (dqk + dv) + m_val * n_val) * eb
        if kind == "dq":
            return (m_val * (dqk + dv) + n_val * (dqk + dv) + m_val * n_val) * eb
        return (n_val * (dqk + dv) + m_val * (dqk + dv) + 2 * m_val * n_val) * eb + 1024

    while _smem_bytes(bm, bn) > budget and (bm > 16 or bn > 16):
        if bn >= bm and bn > 16:
            bn //= 2
        elif bm > 16:
            bm //= 2
        else:
            break
    return bm, bn


def _select_bwd_g_splits(
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_k: int,
    block_n: int,
    *,
    sm100: bool,
) -> int:
    """Choose zero-atomic GQA head-group split count dividing ``num_heads // num_kv_heads``."""
    gqa_ratio = num_heads // num_kv_heads
    if gqa_ratio <= 1:
        return 1
    nb_k = (seq_len_k + block_n - 1) // block_n
    base_ctas = batch * num_kv_heads * nb_k
    threshold = _MIN_DKDV_CTAS_NOSPLIT_SM100 if sm100 else _MIN_DKDV_CTAS_NOSPLIT
    if base_ctas >= threshold:
        return 1
    max_splits = max(1, gqa_ratio // 2) if sm100 else gqa_ratio
    chosen = max_splits
    for d in range(2, max_splits + 1):
        if gqa_ratio % d == 0 and base_ctas * d >= threshold:
            chosen = d
            break
    if gqa_ratio % chosen != 0:
        chosen = 1
        for d in range(max_splits, 1, -1):
            if gqa_ratio % d == 0:
                chosen = d
                break
    return chosen


def _normalize_window(sliding_window) -> tuple[int | None, int | None] | None:
    """Normalize ``sliding_window`` to ``(left, right)`` or ``None`` matching XLA."""
    if sliding_window is None:
        return None
    if isinstance(sliding_window, int):
        w = max(int(sliding_window) - 1, 0)
        return (w, w)
    left, right = sliding_window
    wl = None if left is None else int(left)
    wr = None if right is None else int(right)
    if wl is not None and wl < 0:
        raise ValueError(f"sliding_window left bound must be non-negative, got {wl}.")
    if wr is not None and wr < 0:
        raise ValueError(f"sliding_window right bound must be non-negative, got {wr}.")
    if wl is None and wr is None:
        return None
    return (wl, wr)


def _normalize_segment_ids(ids: jax.Array | None, *, batch: int, seq_len: int, which: str) -> jax.Array | None:
    """Normalize segment IDs to 2D ``(B_or_1, seq_len)`` int32."""
    if ids is None:
        return None
    arr = jnp.asarray(ids, dtype=jnp.int32)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    if arr.ndim != 2:
        raise ValueError(f"{which}_segment_ids must be 2D or 3D, got shape {arr.shape}.")
    if arr.shape[0] not in (1, batch) or arr.shape[1] != seq_len:
        raise ValueError(f"{which}_segment_ids must have shape ({batch}, {seq_len}) or (1, {seq_len}), got {arr.shape}.")
    return arr


def _normalize_positions(pos: jax.Array | None, *, batch: int, seq_len: int, which: str) -> jax.Array | None:
    """Normalize position IDs to 2D ``(B_or_1, seq_len)`` int32."""
    if pos is None:
        return None
    arr = jnp.asarray(pos, dtype=jnp.int32)
    if arr.ndim != 2:
        raise ValueError(f"{which}_positions must be 2D, got shape {arr.shape}.")
    if arr.shape[0] not in (1, batch) or arr.shape[1] != seq_len:
        raise ValueError(f"{which}_positions must have shape ({batch}, {seq_len}) or (1, {seq_len}), got {arr.shape}.")
    return arr


def _normalize_attention_mask(
    attention_mask: jax.Array | None,
    *,
    batch: int,
    num_heads: int,
    q_len: int,
    kv_len: int,
) -> jax.Array | None:
    """Normalize ``attention_mask`` to 4D ``(B_or_1, H_or_1, Q_or_1, K_or_1)`` without copying."""
    if attention_mask is None:
        return None
    m = attention_mask
    if m.ndim == 2:
        if m.shape != (batch, kv_len):
            raise ValueError(f"2D attention_mask must have shape ({batch}, {kv_len}), got {m.shape}.")
        return jnp.reshape(m, (batch, 1, 1, kv_len))
    if m.ndim == 3:
        if m.shape != (batch, q_len, kv_len):
            raise ValueError(f"3D attention_mask must have shape ({batch}, {q_len}, {kv_len}), got {m.shape}.")
        return jnp.reshape(m, (batch, 1, q_len, kv_len))
    if m.ndim == 4:
        if (
            m.shape[0] not in (1, batch)
            or m.shape[1] not in (1, num_heads)
            or m.shape[2] not in (1, q_len)
            or m.shape[3] not in (1, kv_len)
        ):
            raise ValueError(
                f"4D attention_mask must be broadcastable to ({batch}, {num_heads}, {q_len}, {kv_len}), got {m.shape}."
            )
        return m
    raise ValueError(f"Unsupported attention_mask rank {m.ndim} with shape {m.shape}.")


def _normalize_bias(
    bias: jax.Array | None,
    *,
    batch: int,
    num_heads: int,
    q_len: int,
    kv_len: int,
) -> jax.Array | None:
    """Normalize additive ``bias`` to 4D broadcastable to ``(B, H, Q, K)``."""
    if bias is None:
        return None
    if bias.ndim > 4:
        raise ValueError(f"bias must be broadcastable to (B, H, Q, K), got rank {bias.ndim}.")
    b4 = bias if bias.ndim == 4 else jnp.reshape(bias, (1,) * (4 - bias.ndim) + bias.shape)
    if (
        b4.shape[0] not in (1, batch)
        or b4.shape[1] not in (1, num_heads)
        or b4.shape[2] not in (1, q_len)
        or b4.shape[3] not in (1, kv_len)
    ):
        raise ValueError(f"bias shape {bias.shape} is not broadcastable to ({batch}, {num_heads}, {q_len}, {kv_len}).")
    return b4


def _extract_layout_bounds(
    qkv_layouts,
    *,
    batch: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract ``(lower_bounds, upper_bounds)`` 2D int32 arrays from a ``SparseMask`` layout."""
    layout = qkv_layouts[0] if isinstance(qkv_layouts, (tuple, list)) and len(qkv_layouts) > 0 else qkv_layouts
    lb = getattr(layout, "lower_bounds", None)
    ub = getattr(layout, "upper_bounds", None)
    if lb is None or ub is None:
        raise EjkernelRuntimeError(
            "tile-lang blocksparse_attention: qkv_layouts must expose non-None lower_bounds and upper_bounds."
        )
    lb_arr = jnp.asarray(lb, dtype=jnp.int32)
    ub_arr = jnp.asarray(ub, dtype=jnp.int32)
    if lb_arr.ndim == 3:
        if lb_arr.shape[1] != 1:
            raise EjkernelRuntimeError(
                f"tile-lang blocksparse_attention: per-head qkv_layouts ({lb_arr.shape}) are not supported."
            )
        lb_arr = lb_arr[:, 0, :]
        ub_arr = ub_arr[:, 0, :]
    if lb_arr.ndim != 2 or ub_arr.shape != lb_arr.shape or lb_arr.shape[0] not in (1, batch):
        raise EjkernelRuntimeError(
            f"tile-lang blocksparse_attention: incompatible qkv_layouts bounds shapes {lb_arr.shape}, {ub_arr.shape}."
        )
    return lb_arr, ub_arr


def _resolve_mask_builder_and_layouts(
    *,
    mask_builder,
    qkv_layouts,
    attention_mask: jax.Array | None,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    q_len: int,
    kv_len: int,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Resolve optional ``mask_builder`` / ``qkv_layouts`` into layout bounds or static mask.

    Supports:
    - Triton 0-arg ``mask_builder() -> SparseMask | tuple[SparseMask, ...]``.
    - Pallas 5-arg ``mask_builder(q_len, kv_len, num_heads, head_idx, num_reps) -> Mask``
      when static materialization fits within a safe element budget.
    - Explicit ``qkv_layouts`` exposing ``SparseMask`` ``lower_bounds``/``upper_bounds``.

    Raises:
        EjkernelRuntimeError: if a callback/layout cannot be lowered cleanly.
    """
    if mask_builder is not None and qkv_layouts is None:
        try:
            sig = inspect.signature(mask_builder)
            required_pos = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        except (TypeError, ValueError):
            required_pos = []
            has_varargs = False

        if len(required_pos) == 0 and not has_varargs:
            qkv_layouts = mask_builder()
        elif len(required_pos) == 5 or has_varargs:
            num_reps = num_heads // num_kv_heads
            head_masks = [mask_builder(q_len, kv_len, num_heads, h, num_reps) for h in range(num_heads)]
            if all(m is None for m in head_masks):
                return None, None, attention_mask
            if any(m is None for m in head_masks):
                raise EjkernelRuntimeError(
                    "tile-lang blocksparse_attention: mixed None/Mask heads from mask_builder are not supported."
                )
            if q_len * kv_len > 4096 * 4096:
                raise EjkernelRuntimeError(
                    "tile-lang blocksparse_attention: 5-arg Pallas mask_builder for sequences exceeding "
                    "4096x4096 is not supported on TileLang; pass segment/position/sliding_window arguments."
                )
            try:
                first_np = np.asarray(head_masks[0][slice(0, q_len), slice(0, kv_len)], dtype=np.bool_)
                same_all = all(head_masks[h] == head_masks[0] for h in range(1, num_heads))
                if same_all:
                    static_mask = jnp.asarray(first_np[None, None, :, :], dtype=jnp.bool_)
                else:
                    stacked = np.stack(
                        [first_np]
                        + [
                            np.asarray(head_masks[h][slice(0, q_len), slice(0, kv_len)], dtype=np.bool_)
                            for h in range(1, num_heads)
                        ],
                        axis=0,
                    )
                    static_mask = jnp.asarray(stacked[None, :, :, :], dtype=jnp.bool_)
            except Exception as exc:
                raise EjkernelRuntimeError(
                    f"tile-lang blocksparse_attention: could not convert mask_builder output to mask: {exc}"
                ) from exc
            if attention_mask is None:
                attention_mask = static_mask
            else:
                attention_mask = (attention_mask != 0) & static_mask
        else:
            raise EjkernelRuntimeError(
                "tile-lang blocksparse_attention: unsupported mask_builder signature; expected 0-arg SparseMask "
                "builder or 5-arg Pallas Mask builder."
            )

    if qkv_layouts is not None:
        lb, ub = _extract_layout_bounds(qkv_layouts, batch=batch)
        return lb, ub, attention_mask
    return None, None, attention_mask


# =============================================================================
# FFI Builders & Process-Local Compilation Caches
# =============================================================================


def _get_block_stats_ffi(
    *,
    batch: int,
    seq_len: int,
    block_size: int,
    has_seg: bool,
    seg_batch: int,
    seg_dtype,
    has_pos: bool,
    pos_batch: int,
    pos_dtype,
):
    nb = (seq_len + block_size - 1) // block_size
    key = (
        "bs_stats",
        batch,
        seq_len,
        block_size,
        bool(has_seg),
        int(seg_batch),
        str(jnp.dtype(seg_dtype)),
        bool(has_pos),
        int(pos_batch),
        str(jnp.dtype(pos_dtype)),
    )
    with _CACHE_LOCK:
        cached = _STATS_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_block_stats_prim_func(
        batch=batch,
        seq_len=seq_len,
        block_size=block_size,
        has_seg=bool(has_seg),
        seg_batch=int(seg_batch),
        seg_dtype=seg_dtype,
        has_pos=bool(has_pos),
        pos_batch=int(pos_batch),
        pos_dtype=pos_dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((batch, nb, 5), jnp.int32),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _STATS_FFI_CACHE[key] = ffi
    return ffi


def _get_fwd_csr_ffi(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    use_segments: bool,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_layout: bool,
    layout_batch: int,
):
    nb_q = (seq_len_q + block_m - 1) // block_m
    nb_k = (seq_len_k + block_n - 1) // block_n
    key = (
        "bs_fwd_csr",
        batch,
        seq_len_q,
        seq_len_k,
        block_m,
        block_n,
        bool(use_segments),
        bool(causal),
        window,
        bool(use_mask),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_layout),
        int(layout_batch),
    )
    with _CACHE_LOCK:
        cached = _FWD_CSR_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_build_fwd_csr_prim_func(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=block_m,
        block_n=block_n,
        use_segments=bool(use_segments),
        causal=bool(causal),
        window=window,
        use_mask=bool(use_mask),
        mask_shape=tuple(mask_shape),
        mask_dtype=mask_dtype,
        use_layout=bool(use_layout),
        layout_batch=int(layout_batch),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, nb_q, nb_k), jnp.int32),
            jax.ShapeDtypeStruct((batch, nb_q), jnp.int32),
            jax.ShapeDtypeStruct((batch, nb_q, 4), jnp.int32),
        ),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _FWD_CSR_FFI_CACHE[key] = ffi
    return ffi


def _get_dkv_csr_ffi(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    use_segments: bool,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_layout: bool,
    layout_batch: int,
):
    nb_q = (seq_len_q + block_m - 1) // block_m
    nb_k = (seq_len_k + block_n - 1) // block_n
    key = (
        "bs_dkv_csr",
        batch,
        seq_len_q,
        seq_len_k,
        block_m,
        block_n,
        bool(use_segments),
        bool(causal),
        window,
        bool(use_mask),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_layout),
        int(layout_batch),
    )
    with _CACHE_LOCK:
        cached = _DKV_CSR_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_build_dkv_csr_prim_func(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=block_m,
        block_n=block_n,
        use_segments=bool(use_segments),
        causal=bool(causal),
        window=window,
        use_mask=bool(use_mask),
        mask_shape=tuple(mask_shape),
        mask_dtype=mask_dtype,
        use_layout=bool(use_layout),
        layout_batch=int(layout_batch),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, nb_k, nb_q), jnp.int32),
            jax.ShapeDtypeStruct((batch, nb_k), jnp.int32),
            jax.ShapeDtypeStruct((batch, nb_k, 4), jnp.int32),
        ),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DKV_CSR_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_pre_ffi(*, batch: int, num_heads: int, seq_len_q: int, head_dim_v: int, dtype):
    bm = 32 if head_dim_v > 128 else 64
    key = ("bs_pre", batch, num_heads, seq_len_q, head_dim_v, bm, str(jnp.dtype(dtype)))
    with _CACHE_LOCK:
        cached = _PRE_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_preprocess_prim_func(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim_v=head_dim_v,
        block_m=bm,
        dtype=dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _PRE_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_dsink_ffi(*, batch: int, num_heads: int, seq_len_q: int):
    key = ("bs_dsink", batch, num_heads, seq_len_q)
    with _CACHE_LOCK:
        cached = _DSINK_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_dsink_prim_func(batch=batch, num_heads=num_heads, seq_len_q=seq_len_q)
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((num_heads,), jnp.float32),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DSINK_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_reduce_dkdv_ffi(
    *,
    batch: int,
    num_kv_heads: int,
    g_splits: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_n: int,
    dtype,
):
    thr = 128 if max(head_dim_qk, head_dim_v) <= 64 else 256
    key = (
        "bs_red",
        batch,
        num_kv_heads,
        g_splits,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        block_n,
        thr,
        str(jnp.dtype(dtype)),
    )
    with _CACHE_LOCK:
        cached = _REDUCE_DKDV_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_reduce_dkdv_prim_func(
        batch=batch,
        num_kv_heads=num_kv_heads,
        g_splits=g_splits,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_n=block_n,
        dtype=dtype,
        threads=thr,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_qk), dtype),
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_v), dtype),
        ),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _REDUCE_DKDV_FFI_CACHE[key] = ffi
    return ffi


def _get_fwd_sm100_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_bounds: bool,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    logits_soft_cap: float | None,
    use_softmax_aux: bool,
    dtype,
    num_stages: int,
    threads: int,
):
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim_qk, head_dim_v, num_stages, kind="fwd")
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    key = (
        "bs_fwd_sm100",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_bounds),
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        cap_key,
        bool(use_softmax_aux),
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _FWD_SM100_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_fwd_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_bounds=bool(use_bounds),
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        logits_soft_cap=logits_soft_cap,
        use_softmax_aux=bool(use_softmax_aux),
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim_v), dtype),
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
        ),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _FWD_SM100_FFI_CACHE[key] = ffi
    return ffi


def _get_dq_sm100_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_bounds: bool,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    logits_soft_cap: float | None,
    dtype,
    num_stages: int,
    threads: int,
):
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim_qk, head_dim_v, num_stages, kind="dq")
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    key = (
        "bs_dq_sm100",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_bounds),
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        cap_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _DQ_SM100_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_dq_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_bounds=bool(use_bounds),
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        logits_soft_cap=logits_soft_cap,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim_qk), dtype),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DQ_SM100_FFI_CACHE[key] = ffi
    return ffi


def _get_dkv_sm100_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_bounds: bool,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    logits_soft_cap: float | None,
    dtype,
    num_stages: int,
    threads: int,
    g_splits: int,
):
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim_qk, head_dim_v, num_stages, kind="dkv")
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    gs = int(g_splits)
    key = (
        "bs_dkv_sm100",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        gs,
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_bounds),
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        cap_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _DKV_SM100_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    if gs == 1:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_qk), dtype),
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_v), dtype),
        )
    else:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim_qk), jnp.float32),
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim_v), jnp.float32),
        )
    prim = make_bs_bwd_dkv_gqa_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_bounds=bool(use_bounds),
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        logits_soft_cap=logits_soft_cap,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
        g_splits=gs,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DKV_SM100_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_zero_dkv_ffi(
    *,
    num_rows: int,
    head_dim_qk: int,
    head_dim_v: int,
    anchor_dtype,
):
    key = ("bs_zero_dkv_f32", int(num_rows), int(head_dim_qk), int(head_dim_v), str(jnp.dtype(anchor_dtype)))
    with _CACHE_LOCK:
        cached = _ZERO_DKV_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_zero_dkv_prim_func(
        num_rows=int(num_rows),
        head_dim_qk=int(head_dim_qk),
        head_dim_v=int(head_dim_v),
        anchor_dtype=anchor_dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((int(num_rows), int(head_dim_qk)), jnp.float32),
            jax.ShapeDtypeStruct((int(num_rows), int(head_dim_v)), jnp.float32),
        ),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _ZERO_DKV_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_scale_cast_dkv_ffi(
    *,
    num_rows: int,
    head_dim_qk: int,
    head_dim_v: int,
    softmax_scale: float,
    out_dtype,
):
    key = (
        "bs_scale_cast_dkv",
        int(num_rows),
        int(head_dim_qk),
        int(head_dim_v),
        round(float(softmax_scale), 8),
        str(jnp.dtype(out_dtype)),
    )
    with _CACHE_LOCK:
        cached = _SCALE_CAST_DKV_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_scale_cast_dkv_prim_func(
        num_rows=int(num_rows),
        head_dim_qk=int(head_dim_qk),
        head_dim_v=int(head_dim_v),
        softmax_scale=float(softmax_scale),
        out_dtype=out_dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((int(num_rows), int(head_dim_qk)), out_dtype),
            jax.ShapeDtypeStruct((int(num_rows), int(head_dim_v)), out_dtype),
        ),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _SCALE_CAST_DKV_FFI_CACHE[key] = ffi
    return ffi


def _get_fused_qstat_mla_sm100_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_bounds: bool,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    logits_soft_cap: float | None,
    dtype,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    key = (
        "bs_fused_qstat_mla_sm100",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_bounds),
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        cap_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _FUSED_QSTAT_MLA_SM100_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_fused_qstat_mla_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_bounds=bool(use_bounds),
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        logits_soft_cap=logits_soft_cap,
        dtype=dtype,
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim_qk), dtype),
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_qk), jnp.float32),
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_v), jnp.float32),
        ),
        input_output_aliases={11: 1, 12: 2},
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _FUSED_QSTAT_MLA_SM100_FFI_CACHE[key] = ffi
    return ffi


def _get_fwd_sparse_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    use_softmax_aux: bool,
    dtype,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    key = (
        "bs_fwd_sparse",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        bool(use_mask),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_bias),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        cap_key,
        bool(use_softmax_aux),
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _FWD_SPARSE_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_fwd_sparse_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        use_mask=bool(use_mask),
        mask_shape=tuple(mask_shape),
        mask_dtype=mask_dtype,
        use_bias=bool(use_bias),
        bias_shape=tuple(bias_shape),
        bias_dtype=bias_dtype,
        logits_soft_cap=logits_soft_cap,
        use_softmax_aux=bool(use_softmax_aux),
        dtype=dtype,
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim_v), dtype),
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
        ),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _FWD_SPARSE_FFI_CACHE[key] = ffi
    return ffi


def _get_dq_sparse_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    dtype,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    key = (
        "bs_dq_sparse",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        bool(use_mask),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_bias),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        cap_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _DQ_SPARSE_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    prim = make_bs_bwd_dq_sparse_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        use_mask=bool(use_mask),
        mask_shape=tuple(mask_shape),
        mask_dtype=mask_dtype,
        use_bias=bool(use_bias),
        bias_shape=tuple(bias_shape),
        bias_dtype=bias_dtype,
        logits_soft_cap=logits_soft_cap,
        dtype=dtype,
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim_qk), dtype),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DQ_SPARSE_FFI_CACHE[key] = ffi
    return ffi


def _get_dkv_sparse_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    dtype,
    threads: int,
    g_splits: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    cap_key = None if logits_soft_cap is None else round(float(logits_soft_cap), 8)
    gs = int(g_splits)
    key = (
        "bs_dkv_sparse",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim_qk,
        head_dim_v,
        int(block_m),
        int(block_n),
        int(threads),
        gs,
        round(float(softmax_scale), 8),
        bool(causal),
        window,
        bool(use_segments),
        bool(has_q_seg),
        bool(has_kv_seg),
        int(q_seg_batch),
        int(kv_seg_batch),
        bool(use_positions),
        bool(has_q_pos),
        bool(has_kv_pos),
        int(q_pos_batch),
        int(kv_pos_batch),
        bool(use_mask),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_bias),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        cap_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _DKV_SPARSE_FFI_CACHE.get(key)
        if cached is not None:
            return cached
    if gs == 1:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_qk), dtype),
            jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim_v), dtype),
        )
    else:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim_qk), jnp.float32),
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim_v), jnp.float32),
        )
    prim = make_bs_bwd_dkv_sparse_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        use_segments=bool(use_segments),
        has_q_seg=bool(has_q_seg),
        has_kv_seg=bool(has_kv_seg),
        q_seg_batch=int(q_seg_batch),
        kv_seg_batch=int(kv_seg_batch),
        use_positions=bool(use_positions),
        has_q_pos=bool(has_q_pos),
        has_kv_pos=bool(has_kv_pos),
        q_pos_batch=int(q_pos_batch),
        kv_pos_batch=int(kv_pos_batch),
        use_mask=bool(use_mask),
        mask_shape=tuple(mask_shape),
        mask_dtype=mask_dtype,
        use_bias=bool(use_bias),
        bias_shape=tuple(bias_shape),
        bias_dtype=bias_dtype,
        logits_soft_cap=logits_soft_cap,
        dtype=dtype,
        threads=int(threads),
        g_splits=gs,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _DKV_SPARSE_FFI_CACHE[key] = ffi
    return ffi


# =============================================================================
# Metadata / CSR Helpers
# =============================================================================


def _build_fwd_metadata(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    q_seg: jax.Array | None,
    kv_seg: jax.Array | None,
    q_pos: jax.Array | None,
    kv_pos: jax.Array | None,
    attention_mask: jax.Array | None,
    layout_lb: jax.Array | None,
    layout_ub: jax.Array | None,
    causal: bool,
    window: tuple[int | None, int | None] | None,
):
    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_mask = jnp.empty((1, 1, 1, 1), dtype=jnp.bool_)
    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    m_buf = dummy_mask if attention_mask is None else attention_mask
    lb_buf = dummy_i32 if layout_lb is None else layout_lb
    ub_buf = dummy_i32 if layout_ub is None else layout_ub

    q_stats = _get_block_stats_ffi(
        batch=batch,
        seq_len=seq_len_q,
        block_size=block_m,
        has_seg=q_seg is not None,
        seg_batch=int(qs_buf.shape[0]),
        seg_dtype=qs_buf.dtype,
        has_pos=q_pos is not None,
        pos_batch=int(qp_buf.shape[0]),
        pos_dtype=qp_buf.dtype,
    )(qs_buf, qp_buf)
    k_stats = _get_block_stats_ffi(
        batch=batch,
        seq_len=seq_len_k,
        block_size=block_n,
        has_seg=kv_seg is not None,
        seg_batch=int(ks_buf.shape[0]),
        seg_dtype=ks_buf.dtype,
        has_pos=kv_pos is not None,
        pos_batch=int(kp_buf.shape[0]),
        pos_dtype=kp_buf.dtype,
    )(ks_buf, kp_buf)
    active_entries, active_counts, block_bounds = _get_fwd_csr_ffi(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=block_m,
        block_n=block_n,
        use_segments=(q_seg is not None) or (kv_seg is not None),
        causal=causal,
        window=window,
        use_mask=attention_mask is not None,
        mask_shape=tuple(int(x) for x in m_buf.shape),
        mask_dtype=m_buf.dtype,
        use_layout=layout_lb is not None,
        layout_batch=int(lb_buf.shape[0]),
    )(q_stats, k_stats, m_buf, lb_buf, ub_buf)
    return q_stats, k_stats, active_entries, active_counts, block_bounds


def _build_dkv_metadata(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    q_seg: jax.Array | None,
    kv_seg: jax.Array | None,
    q_pos: jax.Array | None,
    kv_pos: jax.Array | None,
    attention_mask: jax.Array | None,
    layout_lb: jax.Array | None,
    layout_ub: jax.Array | None,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    q_stats: jax.Array | None = None,
    k_stats: jax.Array | None = None,
):
    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_mask = jnp.empty((1, 1, 1, 1), dtype=jnp.bool_)
    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    m_buf = dummy_mask if attention_mask is None else attention_mask
    lb_buf = dummy_i32 if layout_lb is None else layout_lb
    ub_buf = dummy_i32 if layout_ub is None else layout_ub

    if q_stats is None:
        q_stats = _get_block_stats_ffi(
            batch=batch,
            seq_len=seq_len_q,
            block_size=block_m,
            has_seg=q_seg is not None,
            seg_batch=int(qs_buf.shape[0]),
            seg_dtype=qs_buf.dtype,
            has_pos=q_pos is not None,
            pos_batch=int(qp_buf.shape[0]),
            pos_dtype=qp_buf.dtype,
        )(qs_buf, qp_buf)
    if k_stats is None:
        k_stats = _get_block_stats_ffi(
            batch=batch,
            seq_len=seq_len_k,
            block_size=block_n,
            has_seg=kv_seg is not None,
            seg_batch=int(ks_buf.shape[0]),
            seg_dtype=ks_buf.dtype,
            has_pos=kv_pos is not None,
            pos_batch=int(kp_buf.shape[0]),
            pos_dtype=kp_buf.dtype,
        )(ks_buf, kp_buf)
    active_entries, active_counts, block_bounds = _get_dkv_csr_ffi(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=block_m,
        block_n=block_n,
        use_segments=(q_seg is not None) or (kv_seg is not None),
        causal=causal,
        window=window,
        use_mask=attention_mask is not None,
        mask_shape=tuple(int(x) for x in m_buf.shape),
        mask_dtype=m_buf.dtype,
        use_layout=layout_lb is not None,
        layout_batch=int(lb_buf.shape[0]),
    )(q_stats, k_stats, m_buf, lb_buf, ub_buf)
    return active_entries, active_counts, block_bounds


# =============================================================================
# Core 1: Blackwell SM100 TMEM + tcgen05 (Forward + Custom VJP Backward)
# =============================================================================


def _sm100_fwd_impl(
    q,
    k,
    v,
    sinks,
    q_seg,
    kv_seg,
    q_pos,
    kv_pos,
    layout_lb,
    layout_ub,
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    use_bounds,
    fwd_bm,
    fwd_bn,
    fwd_stages,
    fwd_threads,
):
    batch, num_heads, seq_len_q, head_dim_qk = q.shape
    _, num_kv_heads, seq_len_k, head_dim_v = v.shape
    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_bounds = jnp.empty((1, 1, 4), dtype=jnp.int32)
    dummy_sink = jnp.empty((1,), dtype=jnp.float32)

    if use_bounds:
        q_stats, k_stats, _, _, block_bounds = _build_fwd_metadata(
            batch=batch,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            block_m=fwd_bm,
            block_n=fwd_bn,
            q_seg=q_seg,
            kv_seg=kv_seg,
            q_pos=q_pos,
            kv_pos=kv_pos,
            attention_mask=None,
            layout_lb=layout_lb,
            layout_ub=layout_ub,
            causal=causal,
            window=window,
        )
    else:
        q_stats = None
        k_stats = None
        block_bounds = dummy_bounds

    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    sink_buf = dummy_sink if sinks is None else sinks

    ffi = _get_fwd_sm100_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=fwd_bm,
        block_n=fwd_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_bounds=use_bounds,
        use_segments=(q_seg is not None) or (kv_seg is not None),
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=(q_pos is not None) or (kv_pos is not None),
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        logits_soft_cap=logits_soft_cap,
        use_softmax_aux=sinks is not None,
        dtype=q.dtype,
        num_stages=fwd_stages,
        threads=fwd_threads,
    )
    o, lse = ffi(q, k, v, qs_buf, ks_buf, qp_buf, kp_buf, block_bounds, sink_buf)
    return o, lse, block_bounds, q_stats, k_stats


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(10, 27)))
def _blocksparse_sm100_tmem_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    sinks: jax.Array | None,
    q_seg: jax.Array | None,
    kv_seg: jax.Array | None,
    q_pos: jax.Array | None,
    kv_pos: jax.Array | None,
    layout_lb: jax.Array | None,
    layout_ub: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    logits_soft_cap: float | None,
    use_bounds: bool,
    fwd_bm: int,
    fwd_bn: int,
    fwd_stages: int,
    fwd_threads: int,
    dq_bm: int,
    dq_bn: int,
    dq_stages: int,
    dq_threads: int,
    dkv_bm: int,
    dkv_bn: int,
    dkv_stages: int,
    dkv_threads: int,
) -> jax.Array:
    """Blackwell SM100 TMEM + ``tcgen05`` differentiable Splash core on native BHTD."""
    _ = dq_bm, dq_bn, dq_stages, dq_threads, dkv_bm, dkv_bn, dkv_stages, dkv_threads
    o, _, _, _, _ = _sm100_fwd_impl(
        q,
        k,
        v,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        layout_lb,
        layout_ub,
        softmax_scale,
        causal,
        window,
        logits_soft_cap,
        use_bounds,
        fwd_bm,
        fwd_bn,
        fwd_stages,
        fwd_threads,
    )
    return o


def _sm100_fwd_vjp(
    q,
    k,
    v,
    sinks,
    q_seg,
    kv_seg,
    q_pos,
    kv_pos,
    layout_lb,
    layout_ub,
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    use_bounds,
    fwd_bm,
    fwd_bn,
    fwd_stages,
    fwd_threads,
    dq_bm,
    dq_bn,
    dq_stages,
    dq_threads,
    dkv_bm,
    dkv_bn,
    dkv_stages,
    dkv_threads,
):
    _ = dq_bm, dq_bn, dq_stages, dq_threads, dkv_bm, dkv_bn, dkv_stages, dkv_threads
    o, lse, block_bounds, q_stats, k_stats = _sm100_fwd_impl(
        q,
        k,
        v,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        layout_lb,
        layout_ub,
        softmax_scale,
        causal,
        window,
        logits_soft_cap,
        use_bounds,
        fwd_bm,
        fwd_bn,
        fwd_stages,
        fwd_threads,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (
        q,
        k,
        v,
        o,
        lse,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        layout_lb,
        layout_ub,
        block_bounds,
        q_stats,
        k_stats,
    )


def _sm100_bwd_vjp(
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    use_bounds,
    fwd_bm,
    fwd_bn,
    fwd_stages,
    fwd_threads,
    dq_bm,
    dq_bn,
    dq_stages,
    dq_threads,
    dkv_bm,
    dkv_bn,
    dkv_stages,
    dkv_threads,
    residual,
    dO,
):
    _ = fwd_stages, fwd_threads
    q, k, v, o, lse, sinks, q_seg, kv_seg, q_pos, kv_pos, layout_lb, layout_ub, fwd_bounds, fwd_q_stats, fwd_k_stats = (
        residual
    )
    batch, num_heads, seq_len_q, head_dim_qk = q.shape
    _, num_kv_heads, seq_len_k, head_dim_v = v.shape

    delta = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim_v=head_dim_v,
        dtype=q.dtype,
    )(o, dO)

    d_sinks = None
    if sinks is not None:
        d_sinks = _get_bwd_dsink_ffi(batch=batch, num_heads=num_heads, seq_len_q=seq_len_q)(sinks, lse, delta)

    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_bounds = jnp.empty((1, 1, 4), dtype=jnp.int32)
    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    use_segments = (q_seg is not None) or (kv_seg is not None)
    use_positions = (q_pos is not None) or (kv_pos is not None)

    if head_dim_qk == 192 and head_dim_v == 128 and layout_lb is None:
        # Q-stationary Fused 5-GEMM dQ+dK+dV at BM=128, BN=128 (cuts 7->5 GEMMs,
        # -27.8% FLOPs, 2x fewer iterations, 62.9 MiB/head L2-resident K/V/dK/dV).
        fused_bm, fused_bn, fused_threads = 128, 128, 256
        if use_bounds:
            if fwd_bm == fused_bm and fwd_bn == fused_bn:
                fused_bounds = fwd_bounds
            else:
                _, _, _, _, fused_bounds = _build_fwd_metadata(
                    batch=batch,
                    seq_len_q=seq_len_q,
                    seq_len_k=seq_len_k,
                    block_m=fused_bm,
                    block_n=fused_bn,
                    q_seg=q_seg,
                    kv_seg=kv_seg,
                    q_pos=q_pos,
                    kv_pos=kv_pos,
                    attention_mask=None,
                    layout_lb=None,
                    layout_ub=None,
                    causal=causal,
                    window=window,
                )
        else:
            fused_bounds = dummy_bounds

        num_kv_rows = batch * num_kv_heads * seq_len_k
        anchor = q.reshape(-1)[:1]
        dk_zero_2d, dv_zero_2d = _get_bwd_zero_dkv_ffi(
            num_rows=num_kv_rows,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            anchor_dtype=q.dtype,
        )(anchor)
        dk_shape = (batch, num_kv_heads, seq_len_k, head_dim_qk)
        dv_shape = (batch, num_kv_heads, seq_len_k, head_dim_v)
        fused_ffi = _get_fused_qstat_mla_sm100_ffi(
            batch=batch,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            block_m=fused_bm,
            block_n=fused_bn,
            softmax_scale=softmax_scale,
            causal=causal,
            window=window,
            use_bounds=use_bounds,
            use_segments=use_segments,
            has_q_seg=q_seg is not None,
            has_kv_seg=kv_seg is not None,
            q_seg_batch=int(qs_buf.shape[0]),
            kv_seg_batch=int(ks_buf.shape[0]),
            use_positions=use_positions,
            has_q_pos=q_pos is not None,
            has_kv_pos=kv_pos is not None,
            q_pos_batch=int(qp_buf.shape[0]),
            kv_pos_batch=int(kp_buf.shape[0]),
            logits_soft_cap=logits_soft_cap,
            dtype=q.dtype,
            threads=fused_threads,
        )
        dq, dk_fp32, dv_fp32 = fused_ffi(
            q,
            k,
            v,
            dO,
            lse,
            delta,
            qs_buf,
            ks_buf,
            qp_buf,
            kp_buf,
            fused_bounds,
            dk_zero_2d.reshape(dk_shape),
            dv_zero_2d.reshape(dv_shape),
        )
        dk_2d, dv_2d = _get_bwd_scale_cast_dkv_ffi(
            num_rows=num_kv_rows,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            softmax_scale=softmax_scale,
            out_dtype=q.dtype,
        )(dk_fp32.reshape(num_kv_rows, head_dim_qk), dv_fp32.reshape(num_kv_rows, head_dim_v))
        return dq, dk_2d.reshape(dk_shape), dv_2d.reshape(dv_shape), d_sinks, None, None, None, None, None, None

    if use_bounds:
        if dq_bm == fwd_bm and dq_bn == fwd_bn:
            dq_bounds = fwd_bounds
        else:
            _, _, _, _, dq_bounds = _build_fwd_metadata(
                batch=batch,
                seq_len_q=seq_len_q,
                seq_len_k=seq_len_k,
                block_m=dq_bm,
                block_n=dq_bn,
                q_seg=q_seg,
                kv_seg=kv_seg,
                q_pos=q_pos,
                kv_pos=kv_pos,
                attention_mask=None,
                layout_lb=layout_lb,
                layout_ub=layout_ub,
                causal=causal,
                window=window,
            )
        reuse_qs = fwd_q_stats if dkv_bm == fwd_bm else None
        reuse_ks = fwd_k_stats if dkv_bn == fwd_bn else None
        _, _, dkv_bounds = _build_dkv_metadata(
            batch=batch,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            block_m=dkv_bm,
            block_n=dkv_bn,
            q_seg=q_seg,
            kv_seg=kv_seg,
            q_pos=q_pos,
            kv_pos=kv_pos,
            attention_mask=None,
            layout_lb=layout_lb,
            layout_ub=layout_ub,
            causal=causal,
            window=window,
            q_stats=reuse_qs,
            k_stats=reuse_ks,
        )
    else:
        dq_bounds = dummy_bounds
        dkv_bounds = dummy_bounds

    g_splits = _select_bwd_g_splits(batch, num_heads, num_kv_heads, seq_len_k, dkv_bn, sm100=True)
    dkv_ffi = _get_dkv_sm100_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=dkv_bm,
        block_n=dkv_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_bounds=use_bounds,
        use_segments=use_segments,
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=use_positions,
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        logits_soft_cap=logits_soft_cap,
        dtype=q.dtype,
        num_stages=dkv_stages,
        threads=dkv_threads,
        g_splits=g_splits,
    )
    dk_raw, dv_raw = dkv_ffi(q, k, v, dO, lse, delta, qs_buf, ks_buf, qp_buf, kp_buf, dkv_bounds)
    if g_splits == 1:
        dk, dv = dk_raw, dv_raw
    else:
        dk, dv = _get_bwd_reduce_dkdv_ffi(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=g_splits,
            seq_len_k=seq_len_k,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            block_n=dkv_bn,
            dtype=q.dtype,
        )(dk_raw, dv_raw)

    dq_ffi = _get_dq_sm100_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=dq_bm,
        block_n=dq_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_bounds=use_bounds,
        use_segments=use_segments,
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=use_positions,
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        logits_soft_cap=logits_soft_cap,
        dtype=q.dtype,
        num_stages=dq_stages,
        threads=dq_threads,
    )
    dq = dq_ffi(q, k, v, dO, lse, delta, qs_buf, ks_buf, qp_buf, kp_buf, dq_bounds)
    return dq, dk, dv, d_sinks, None, None, None, None, None, None


_blocksparse_sm100_tmem_core.defvjp(_sm100_fwd_vjp, _sm100_bwd_vjp)


# =============================================================================
# Core 2: General CSR Block-Sparse (Forward + Custom VJP Backward)
# =============================================================================


def _sparse_fwd_impl(
    q,
    k,
    v,
    sinks,
    q_seg,
    kv_seg,
    q_pos,
    kv_pos,
    attention_mask,
    bias,
    layout_lb,
    layout_ub,
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    fwd_bm,
    fwd_bn,
    fwd_threads,
):
    batch, num_heads, seq_len_q, head_dim_qk = q.shape
    _, num_kv_heads, seq_len_k, head_dim_v = v.shape
    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_mask = jnp.empty((1, 1, 1, 1), dtype=jnp.bool_)
    dummy_bias = jnp.empty((1, 1, 1, 1), dtype=q.dtype)
    dummy_sink = jnp.empty((1,), dtype=jnp.float32)

    q_stats, k_stats, active_entries, active_counts, _ = _build_fwd_metadata(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=fwd_bm,
        block_n=fwd_bn,
        q_seg=q_seg,
        kv_seg=kv_seg,
        q_pos=q_pos,
        kv_pos=kv_pos,
        attention_mask=attention_mask,
        layout_lb=layout_lb,
        layout_ub=layout_ub,
        causal=causal,
        window=window,
    )

    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    m_buf = dummy_mask if attention_mask is None else attention_mask
    b_buf = dummy_bias if bias is None else bias
    sink_buf = dummy_sink if sinks is None else sinks

    ffi = _get_fwd_sparse_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=fwd_bm,
        block_n=fwd_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_segments=(q_seg is not None) or (kv_seg is not None),
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=(q_pos is not None) or (kv_pos is not None),
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        use_mask=attention_mask is not None,
        mask_shape=tuple(int(x) for x in m_buf.shape),
        mask_dtype=m_buf.dtype,
        use_bias=bias is not None,
        bias_shape=tuple(int(x) for x in b_buf.shape),
        bias_dtype=b_buf.dtype,
        logits_soft_cap=logits_soft_cap,
        use_softmax_aux=sinks is not None,
        dtype=q.dtype,
        threads=fwd_threads,
    )
    o, lse = ffi(q, k, v, qs_buf, ks_buf, qp_buf, kp_buf, m_buf, b_buf, sink_buf, active_entries, active_counts)
    return o, lse, q_stats, k_stats, active_entries, active_counts


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(12, 22)))
def _blocksparse_sparse_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    sinks: jax.Array | None,
    q_seg: jax.Array | None,
    kv_seg: jax.Array | None,
    q_pos: jax.Array | None,
    kv_pos: jax.Array | None,
    attention_mask: jax.Array | None,
    bias: jax.Array | None,
    layout_lb: jax.Array | None,
    layout_ub: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    logits_soft_cap: float | None,
    fwd_bm: int,
    fwd_bn: int,
    fwd_threads: int,
    bwd_bm: int,
    bwd_bn: int,
    bwd_threads: int,
) -> jax.Array:
    """General CSR block-sparse differentiable core on native BHTD."""
    _ = bwd_bm, bwd_bn, bwd_threads
    o, _, _, _, _, _ = _sparse_fwd_impl(
        q,
        k,
        v,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        attention_mask,
        bias,
        layout_lb,
        layout_ub,
        softmax_scale,
        causal,
        window,
        logits_soft_cap,
        fwd_bm,
        fwd_bn,
        fwd_threads,
    )
    return o


def _sparse_fwd_vjp(
    q,
    k,
    v,
    sinks,
    q_seg,
    kv_seg,
    q_pos,
    kv_pos,
    attention_mask,
    bias,
    layout_lb,
    layout_ub,
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    fwd_bm,
    fwd_bn,
    fwd_threads,
    bwd_bm,
    bwd_bn,
    bwd_threads,
):
    _ = bwd_bm, bwd_bn, bwd_threads
    o, lse, q_stats, k_stats, active_entries, active_counts = _sparse_fwd_impl(
        q,
        k,
        v,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        attention_mask,
        bias,
        layout_lb,
        layout_ub,
        softmax_scale,
        causal,
        window,
        logits_soft_cap,
        fwd_bm,
        fwd_bn,
        fwd_threads,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (
        q,
        k,
        v,
        o,
        lse,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        attention_mask,
        bias,
        layout_lb,
        layout_ub,
        q_stats,
        k_stats,
        active_entries,
        active_counts,
    )


def _sparse_bwd_vjp(
    softmax_scale,
    causal,
    window,
    logits_soft_cap,
    fwd_bm,
    fwd_bn,
    fwd_threads,
    bwd_bm,
    bwd_bn,
    bwd_threads,
    residual,
    dO,
):
    _ = fwd_threads
    (
        q,
        k,
        v,
        o,
        lse,
        sinks,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        attention_mask,
        bias,
        layout_lb,
        layout_ub,
        fwd_q_stats,
        fwd_k_stats,
        fwd_entries,
        fwd_counts,
    ) = residual
    batch, num_heads, seq_len_q, head_dim_qk = q.shape
    _, num_kv_heads, seq_len_k, head_dim_v = v.shape

    delta = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim_v=head_dim_v,
        dtype=q.dtype,
    )(o, dO)

    d_sinks = None
    if sinks is not None:
        d_sinks = _get_bwd_dsink_ffi(batch=batch, num_heads=num_heads, seq_len_q=seq_len_q)(sinks, lse, delta)

    if bwd_bm == fwd_bm and bwd_bn == fwd_bn:
        dq_entries, dq_counts = fwd_entries, fwd_counts
        bwd_q_stats, bwd_k_stats = fwd_q_stats, fwd_k_stats
    else:
        bwd_q_stats, bwd_k_stats, dq_entries, dq_counts, _ = _build_fwd_metadata(
            batch=batch,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            block_m=bwd_bm,
            block_n=bwd_bn,
            q_seg=q_seg,
            kv_seg=kv_seg,
            q_pos=q_pos,
            kv_pos=kv_pos,
            attention_mask=attention_mask,
            layout_lb=layout_lb,
            layout_ub=layout_ub,
            causal=causal,
            window=window,
        )

    dkv_entries, dkv_counts, _ = _build_dkv_metadata(
        batch=batch,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        block_m=bwd_bm,
        block_n=bwd_bn,
        q_seg=q_seg,
        kv_seg=kv_seg,
        q_pos=q_pos,
        kv_pos=kv_pos,
        attention_mask=attention_mask,
        layout_lb=layout_lb,
        layout_ub=layout_ub,
        causal=causal,
        window=window,
        q_stats=bwd_q_stats,
        k_stats=bwd_k_stats,
    )

    dummy_i32 = jnp.empty((1, 1), dtype=jnp.int32)
    dummy_mask = jnp.empty((1, 1, 1, 1), dtype=jnp.bool_)
    dummy_bias = jnp.empty((1, 1, 1, 1), dtype=q.dtype)
    qs_buf = dummy_i32 if q_seg is None else q_seg
    ks_buf = dummy_i32 if kv_seg is None else kv_seg
    qp_buf = dummy_i32 if q_pos is None else q_pos
    kp_buf = dummy_i32 if kv_pos is None else kv_pos
    m_buf = dummy_mask if attention_mask is None else attention_mask
    b_buf = dummy_bias if bias is None else bias
    use_segments = (q_seg is not None) or (kv_seg is not None)
    use_positions = (q_pos is not None) or (kv_pos is not None)

    g_splits = _select_bwd_g_splits(batch, num_heads, num_kv_heads, seq_len_k, bwd_bn, sm100=False)
    dkv_ffi = _get_dkv_sparse_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=bwd_bm,
        block_n=bwd_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_segments=use_segments,
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=use_positions,
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        use_mask=attention_mask is not None,
        mask_shape=tuple(int(x) for x in m_buf.shape),
        mask_dtype=m_buf.dtype,
        use_bias=bias is not None,
        bias_shape=tuple(int(x) for x in b_buf.shape),
        bias_dtype=b_buf.dtype,
        logits_soft_cap=logits_soft_cap,
        dtype=q.dtype,
        threads=bwd_threads,
        g_splits=g_splits,
    )
    dk_raw, dv_raw = dkv_ffi(
        q, k, v, dO, lse, delta, qs_buf, ks_buf, qp_buf, kp_buf, m_buf, b_buf, dkv_entries, dkv_counts
    )
    if g_splits == 1:
        dk, dv = dk_raw, dv_raw
    else:
        dk, dv = _get_bwd_reduce_dkdv_ffi(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=g_splits,
            seq_len_k=seq_len_k,
            head_dim_qk=head_dim_qk,
            head_dim_v=head_dim_v,
            block_n=bwd_bn,
            dtype=q.dtype,
        )(dk_raw, dv_raw)

    dq_ffi = _get_dq_sparse_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        block_m=bwd_bm,
        block_n=bwd_bn,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        use_segments=use_segments,
        has_q_seg=q_seg is not None,
        has_kv_seg=kv_seg is not None,
        q_seg_batch=int(qs_buf.shape[0]),
        kv_seg_batch=int(ks_buf.shape[0]),
        use_positions=use_positions,
        has_q_pos=q_pos is not None,
        has_kv_pos=kv_pos is not None,
        q_pos_batch=int(qp_buf.shape[0]),
        kv_pos_batch=int(kp_buf.shape[0]),
        use_mask=attention_mask is not None,
        mask_shape=tuple(int(x) for x in m_buf.shape),
        mask_dtype=m_buf.dtype,
        use_bias=bias is not None,
        bias_shape=tuple(int(x) for x in b_buf.shape),
        bias_dtype=b_buf.dtype,
        logits_soft_cap=logits_soft_cap,
        dtype=q.dtype,
        threads=bwd_threads,
    )
    dq = dq_ffi(q, k, v, dO, lse, delta, qs_buf, ks_buf, qp_buf, kp_buf, m_buf, b_buf, dq_entries, dq_counts)
    return dq, dk, dv, d_sinks, None, None, None, None, None, None, None, None


_blocksparse_sparse_core.defvjp(_sparse_fwd_vjp, _sparse_bwd_vjp)


# =============================================================================
# Tile & Config Resolution + Public Implementation Entrypoint
# =============================================================================


def _resolve_sm100_tmem_config(
    head_dim_qk: int,
    head_dim_v: int,
    fwd_params,
    bwd_params,
    *,
    use_bounds: bool,
):
    """Resolve SM100 TMEM + ``tcgen05`` tile/stage/thread parameters."""
    max_d = max(head_dim_qk, head_dim_v)
    is_d256 = head_dim_qk == 256 and head_dim_v == 256
    fwd_bm = 128
    if max_d > 128:
        # Split-D SM100 TMEM tiles:
        # - (192, 128) MLA: fwd 128x64 stg=3 (184 KiB, 256 TMEM cols), dq 128x64 stg=2
        #   (176 KiB, 384 TMEM cols), dkv 64x128 stg=2 (193 KiB, 512 TMEM cols).
        # - (256, 256): fwd 128x64 stg=2 (208 KiB, 384 TMEM cols), dq 128x64 stg=1
        #   (208 KiB, 384 TMEM cols), dkv 64x128 stg=1 (208 KiB, 512 TMEM cols).
        fwd_bn = 64
        req_fwd_stages = 2 if (use_bounds or is_d256) else 3
        fwd_threads = 256
    else:
        fwd_bn = 128
        req_fwd_stages = 2 if (use_bounds or max_d == 128) else 3
        fwd_threads = 128 if head_dim_v == 64 else 256

    if fwd_params is not None and max_d <= 128:
        fqb = getattr(fwd_params, "q_blocksize", None)
        fkvb = getattr(fwd_params, "kv_blocksize", None)
        is_legacy_hint = fqb is not None and fkvb is not None and int(fqb) <= 64 and int(fkvb) <= 64
        if not is_legacy_hint:
            if fkvb is not None and int(fkvb) == 64:
                fwd_bn = 64
            ns = getattr(fwd_params, "num_stages", None)
            if ns is not None:
                req_fwd_stages = int(ns)
            nw = getattr(fwd_params, "num_warps", None)
            if nw is not None:
                fwd_threads = 128 if int(nw) <= 4 else 256

    fwd_stages = _clamp_sm100_tmem_stages(fwd_bm, fwd_bn, head_dim_qk, head_dim_v, req_fwd_stages, kind="fwd")

    if max_d == 64:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 128, 256, 2
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 128, 128, 256, 2
    elif is_d256:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 64, 256, 1
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 64, 128, 256, 1
    elif max_d > 128:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 64, 256, 2
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 64, 128, 256, 2
    else:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 64, 256, 2 if use_bounds else 3
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 64, 128, 256, 2

    if bwd_params is not None and max_d <= 128:
        bqb = getattr(bwd_params, "q_blocksize", None)
        bkvb = getattr(bwd_params, "kv_blocksize", None)
        is_legacy_bwd = bqb is not None and bkvb is not None and int(bqb) <= 64 and int(bkvb) <= 64
        if not is_legacy_bwd:
            ns = getattr(bwd_params, "num_stages", None)
            if ns is not None:
                req_dq_stages = int(ns)
                req_dkv_stages = int(ns)
            nw = getattr(bwd_params, "num_warps", None)
            if nw is not None:
                bwd_thr = 128 if int(nw) <= 4 else 256
                dq_threads = bwd_thr
                dkv_threads = bwd_thr

    dq_stages = _clamp_sm100_tmem_stages(dq_bm, dq_bn, head_dim_qk, head_dim_v, req_dq_stages, kind="dq")
    dkv_stages = _clamp_sm100_tmem_stages(dkv_bm, dkv_bn, head_dim_qk, head_dim_v, req_dkv_stages, kind="dkv")
    return (
        fwd_bm,
        fwd_bn,
        fwd_stages,
        fwd_threads,
        dq_bm,
        dq_bn,
        dq_stages,
        dq_threads,
        dkv_bm,
        dkv_bn,
        dkv_stages,
        dkv_threads,
    )


def _resolve_sparse_config(
    head_dim_qk: int,
    head_dim_v: int,
    seq_len_q: int,
    seq_len_k: int,
    dtype,
    fwd_params,
    bwd_params,
    *,
    has_layout: bool,
    layout_q_blocks: int | None,
):
    """Resolve tile sizes and threads for the general CSR block-sparse kernels."""
    is_low_prec = jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
    max_d = max(head_dim_qk, head_dim_v)
    if is_low_prec and max_d <= 128:
        fwd_bm, fwd_bn, fwd_threads = 64, 64, 128
        bwd_bm, bwd_bn, bwd_threads = 64, 64, 128
    elif is_low_prec:
        fwd_bm, fwd_bn, fwd_threads = 64, 64, 128
        bwd_bm, bwd_bn, bwd_threads = 32, 64, 128
    else:
        fwd_bm, fwd_bn, fwd_threads = 64, 32, 128
        bwd_bm, bwd_bn, bwd_threads = 32, 32, 128

    if fwd_params is not None:
        qb = getattr(fwd_params, "q_blocksize", None)
        kb = getattr(fwd_params, "kv_blocksize", None)
        nw = getattr(fwd_params, "num_warps", None)
        if qb is not None:
            fwd_bm = max(16, min(128, int(qb)))
        if kb is not None:
            fwd_bn = max(16, min(128, int(kb)))
        if nw is not None:
            fwd_threads = max(32, min(256, int(nw) * 32))

    if bwd_params is not None:
        qb = getattr(bwd_params, "q_blocksize", None)
        kb = getattr(bwd_params, "kv_blocksize", None)
        nw = getattr(bwd_params, "num_warps", None)
        if qb is not None:
            bwd_bm = max(16, min(128, int(qb)))
        if kb is not None:
            bwd_bn = max(16, min(128, int(kb)))
        if nw is not None:
            bwd_threads = max(32, min(256, int(nw) * 32))

    if has_layout and layout_q_blocks is not None:
        if (seq_len_q + fwd_bm - 1) // fwd_bm != layout_q_blocks:
            matched_bm = None
            for cand in (16, 32, 64, 128):
                if (seq_len_q + cand - 1) // cand == layout_q_blocks:
                    matched_bm = cand
                    break
            if matched_bm is None:
                raise EjkernelRuntimeError(
                    f"tile-lang blocksparse_attention: qkv_layouts q_blocks={layout_q_blocks} is incompatible "
                    f"with seq_len_q={seq_len_q} and supported TileLang block sizes (16, 32, 64, 128)."
                )
            fwd_bm = matched_bm
        bwd_bm, bwd_bn = fwd_bm, fwd_bn

    fwd_bm, fwd_bn = _fit_sparse_tile_to_smem(fwd_bm, fwd_bn, head_dim_qk, head_dim_v, dtype, kind="fwd")
    bwd_bm, bwd_bn = _fit_sparse_tile_to_smem(bwd_bm, bwd_bn, head_dim_qk, head_dim_v, dtype, kind="dkv")
    if has_layout and layout_q_blocks is not None:
        if (seq_len_q + fwd_bm - 1) // fwd_bm != layout_q_blocks:
            raise EjkernelRuntimeError(
                f"tile-lang blocksparse_attention: SMEM-fitted block_m={fwd_bm} no longer matches "
                f"qkv_layouts q_blocks={layout_q_blocks}."
            )
        bwd_bm, bwd_bn = fwd_bm, fwd_bn
    _ = seq_len_k
    return fwd_bm, fwd_bn, fwd_threads, bwd_bm, bwd_bn, bwd_threads


def blocksparse_attention_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    kv_positions: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    bias: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    sequence_parallelism_mesh_axis_name: str | None = None,
    logits_soft_cap: float | None = None,
    qkv_layouts=None,
    softmax_scale: float | None = None,
    fwd_params=None,
    bwd_params=None,
    mask_builder=None,
    sliding_window: int | tuple[int, int] | None = None,
    chunk_size: int | None = None,
    causal: bool = True,
    fused_backward: bool = False,
) -> jax.Array:
    """Native BHTD TileLang Splash / block-sparse attention (forward + backward)."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError(
            "tile-lang blocksparse_attention requires both `tilelang` and `jax_tvm_ffi` to be importable."
        )
    if sequence_parallelism_mesh_axis_name is not None:
        raise EjkernelRuntimeError(
            "tile-lang blocksparse_attention: native sequence_parallelism_mesh_axis_name coordination "
            "is not implemented; use Ulysses sequence parallelism via ejkernel.modules.blocksparse_attention."
        )
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must be rank-4 (B, H, N, D) tensors.")

    batch, num_heads, seq_len_q, head_dim_qk = (int(x) for x in query.shape)
    b_k, num_kv_heads, seq_len_k, d_k = (int(x) for x in key.shape)
    b_v, h_v, n_v, head_dim_v = (int(x) for x in value.shape)
    if b_k != batch or b_v != batch or h_v != num_kv_heads or n_v != seq_len_k or d_k != head_dim_qk:
        raise ValueError(f"Incompatible Q/K/V shapes: query={query.shape}, key={key.shape}, value={value.shape}.")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must divide num_heads ({num_heads}).")

    if key.dtype != query.dtype:
        key = key.astype(query.dtype)
    if value.dtype != query.dtype:
        value = value.astype(query.dtype)

    scale = (1.0 / math.sqrt(head_dim_qk)) if softmax_scale is None else float(softmax_scale)
    window = _normalize_window(sliding_window)

    q_seg = _normalize_segment_ids(q_segment_ids, batch=batch, seq_len=seq_len_q, which="q")
    kv_seg = _normalize_segment_ids(kv_segment_ids, batch=batch, seq_len=seq_len_k, which="kv")
    if kv_seg is None and q_seg is not None and seq_len_k == seq_len_q:
        kv_seg = q_seg
    if q_seg is None and kv_seg is not None and seq_len_k == seq_len_q:
        q_seg = kv_seg

    q_pos = _normalize_positions(q_positions, batch=batch, seq_len=seq_len_q, which="q")
    kv_pos = _normalize_positions(kv_positions, batch=batch, seq_len=seq_len_k, which="kv")

    mask_4d = _normalize_attention_mask(
        attention_mask,
        batch=batch,
        num_heads=num_heads,
        q_len=seq_len_q,
        kv_len=seq_len_k,
    )
    bias_4d = _normalize_bias(
        bias,
        batch=batch,
        num_heads=num_heads,
        q_len=seq_len_q,
        kv_len=seq_len_k,
    )

    layout_lb, layout_ub, mask_4d = _resolve_mask_builder_and_layouts(
        mask_builder=mask_builder,
        qkv_layouts=qkv_layouts,
        attention_mask=mask_4d,
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        q_len=seq_len_q,
        kv_len=seq_len_k,
    )
    if mask_4d is not None:
        mask_4d = _normalize_attention_mask(
            mask_4d,
            batch=batch,
            num_heads=num_heads,
            q_len=seq_len_q,
            kv_len=seq_len_k,
        )

    sinks_1d = None
    if softmax_aux is not None:
        sinks_1d = reduce_sinks_to_per_head(softmax_aux, num_q_heads=num_heads, num_kv_heads=num_kv_heads)

    _ = chunk_size, fused_backward

    use_bounds = (
        (q_seg is not None)
        or (kv_seg is not None)
        or (q_pos is not None)
        or (kv_pos is not None)
        or (layout_lb is not None)
    )
    can_sm100 = (
        is_sm100_gpu()
        and jnp.dtype(query.dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
        and (head_dim_qk, head_dim_v) in _SM100_SUPPORTED_HEAD_DIM_PAIRS
        and mask_4d is None
        and bias_4d is None
        and (layout_lb is None or int(layout_lb.shape[-1]) == (seq_len_q + 127) // 128)
    )

    if can_sm100:
        (
            fwd_bm,
            fwd_bn,
            fwd_stages,
            fwd_threads,
            dq_bm,
            dq_bn,
            dq_stages,
            dq_threads,
            dkv_bm,
            dkv_bn,
            dkv_stages,
            dkv_threads,
        ) = _resolve_sm100_tmem_config(
            head_dim_qk,
            head_dim_v,
            fwd_params,
            bwd_params,
            use_bounds=use_bounds,
        )
        # If qkv_layouts is supplied, backward must use the same (128, 128) block grid as the layout.
        if layout_lb is not None and (dq_bm != fwd_bm or dq_bn != fwd_bn or dkv_bm != fwd_bm or dkv_bn != fwd_bn):
            can_sm100 = False

    if can_sm100:
        return _blocksparse_sm100_tmem_core(
            query,
            key,
            value,
            sinks_1d,
            q_seg,
            kv_seg,
            q_pos,
            kv_pos,
            layout_lb,
            layout_ub,
            float(scale),
            bool(causal),
            window,
            None if logits_soft_cap is None else float(logits_soft_cap),
            bool(use_bounds),
            int(fwd_bm),
            int(fwd_bn),
            int(fwd_stages),
            int(fwd_threads),
            int(dq_bm),
            int(dq_bn),
            int(dq_stages),
            int(dq_threads),
            int(dkv_bm),
            int(dkv_bn),
            int(dkv_stages),
            int(dkv_threads),
        )

    fwd_bm, fwd_bn, fwd_threads, bwd_bm, bwd_bn, bwd_threads = _resolve_sparse_config(
        head_dim_qk,
        head_dim_v,
        seq_len_q,
        seq_len_k,
        query.dtype,
        fwd_params,
        bwd_params,
        has_layout=layout_lb is not None,
        layout_q_blocks=None if layout_lb is None else int(layout_lb.shape[-1]),
    )
    return _blocksparse_sparse_core(
        query,
        key,
        value,
        sinks_1d,
        q_seg,
        kv_seg,
        q_pos,
        kv_pos,
        mask_4d,
        bias_4d,
        layout_lb,
        layout_ub,
        float(scale),
        bool(causal),
        window,
        None if logits_soft_cap is None else float(logits_soft_cap),
        int(fwd_bm),
        int(fwd_bn),
        int(fwd_threads),
        int(bwd_bm),
        int(bwd_bn),
        int(bwd_threads),
    )


__all__ = ["blocksparse_attention_tilelang", "is_sm100_gpu"]
