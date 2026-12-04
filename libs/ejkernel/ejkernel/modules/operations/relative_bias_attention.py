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

"""Tiled Relative-Position-Bias + Per-Token-Sink Attention module with automatic dispatch.

Provides the public :class:`RelativeBiasAttention` kernel wrapper and
:func:`relative_bias_attention` functional entry point supporting:

- Low-rank bounded backward relative bias ``(rel_states [B, Q, Hq, d_rel],
  rel_proj [d_rel, rel_extent])`` computed on the fly per tile without ever
  materializing ``[B, H, Q, K]`` or ``[B, H, Q, rel_extent]`` tensors.
- 1-D, 2-D, 3-D, and 4-D per-token attention sinks (``softmax_aux``).
- Causal and sliding-window masking, GQA, packed ``q_segment_ids`` /
  ``kv_segment_ids``, explicit ``q_positions`` / ``kv_positions``, and
  sequence parallelism (``sp > 1``) via ``shard_map`` — automatically using
  neighbor ``lax.ppermute`` halo exchange for sliding-window layers whose
  window fits in a single neighbor shard, and falling back to Ulysses
  ``all_to_all`` for full attention or wider windows.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Literal

import jax
from jax import lax, shard_map
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    BwdParams,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    FwdParams,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from ._sequence_parallel import (
    gather_sequence_metadata,
    local_head_count,
    plan_ulysses_heads,
    slice_heads_for_rank,
    spec_uses_axis,
    ulysses_secondary_to_full_seq,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import RelativeBiasAttentionConfig

_OPTIONAL_ARRAY_FIELDS = (
    "rel_states",
    "rel_proj",
    "softmax_aux",
    "q_segment_ids",
    "kv_segment_ids",
    "q_positions",
    "kv_positions",
    "attention_mask",
)


@dataclasses.dataclass(frozen=True)
class SlidingWindowHaloPlan:
    """Resolved neighbor halo-exchange plan for sequence-sharded sliding-window attention.

    When a sliding window bounds each query's attention reach within one
    adjacent sequence-parallel shard (``w_left <= local_seq_len`` and, for
    non-causal attention, ``w_right <= local_seq_len``), every rank keeps all
    of its local heads and exchanges only boundary KV tokens with its immediate
    left/right neighbors via open-chain ``jax.lax.ppermute`` collectives (zero
    wrap-around traffic between ranks ``sp - 1`` and ``0``).

    Reverse-mode autodiff through ``jax.lax.ppermute`` automatically emits the
    exact reverse-chain ``ppermute`` routing halo KV gradients back to the
    originating neighbor rank while dropping masked out-of-bounds halo
    gradients.
    """

    axis_name: str
    sp_size: int
    local_seq_len: int
    left_halo: int
    left_send: int
    left_pad: int
    right_halo: int
    right_send: int
    right_pad: int


def _normalize_sliding_window_bounds(sliding_window: int | tuple[int, int] | None) -> tuple[int, int] | None:
    """Normalize HF-convention ``sliding_window`` into inclusive ``(w_left, w_right)`` bounds."""
    if sliding_window is None:
        return None
    if isinstance(sliding_window, int):
        if sliding_window < 0:
            return None
        w = max(int(sliding_window) - 1, 0)
        return (w, w)
    w_left, w_right = int(sliding_window[0]), int(sliding_window[1])
    if w_left < 0 or w_right < 0:
        return None
    return (w_left, w_right)


def plan_sliding_window_halo(
    local_seq_len: int,
    sliding_window: int | tuple[int, int] | None,
    sp_size: int,
    axis_name: str,
    *,
    causal: bool = True,
    left_align: int = 1,
    max_over_send: int = 16,
) -> SlidingWindowHaloPlan | None:
    """Build a :class:`SlidingWindowHaloPlan` when the window fits in one neighbor shard.

    Args:
        local_seq_len: Per-rank sequence length ``global_seq_len // sp_size``.
        sliding_window: HF window size ``W`` or ``(w_left, w_right)`` tuple.
        sp_size: Mesh axis size along ``axis_name``.
        axis_name: Sequence-parallel mesh axis name.
        causal: When ``True``, the right window is clipped to ``0`` (left-only halo).
        left_align: Optional alignment multiple for ``left_halo`` (e.g. ``128`` for
            block-aligned TPU Pallas kernels).
        max_over_send: When ``left_halo <= local_seq_len`` and
            ``left_halo - w_left <= max_over_send``, exchange ``left_halo`` tokens
            directly instead of exchanging ``w_left`` tokens and left-padding,
            keeping slices aligned with zero extra pad copies.

    Returns:
        A :class:`SlidingWindowHaloPlan`, or ``None`` if halo exchange is ineligible.
    """
    if sp_size <= 1 or local_seq_len <= 0:
        return None
    bounds = _normalize_sliding_window_bounds(sliding_window)
    if bounds is None:
        return None
    w_left, w_right = bounds
    if causal:
        w_right = 0
    if w_left > local_seq_len or w_right > local_seq_len:
        return None

    if w_left == 0:
        left_halo = left_send = left_pad = 0
    else:
        align = max(1, int(left_align))
        left_halo = ((w_left + align - 1) // align) * align
        if left_halo <= local_seq_len and (left_halo - w_left) <= max_over_send:
            left_send = left_halo
            left_pad = 0
        else:
            left_send = w_left
            left_pad = left_halo - w_left

    right_halo = w_right
    right_send = w_right
    right_pad = 0
    return SlidingWindowHaloPlan(
        axis_name=axis_name,
        sp_size=sp_size,
        local_seq_len=local_seq_len,
        left_halo=left_halo,
        left_send=left_send,
        left_pad=left_pad,
        right_halo=right_halo,
        right_send=right_send,
        right_pad=right_pad,
    )


def _localize_seq_tensor(x: Array, plan: SlidingWindowHaloPlan, *, seq_axis: int, is_sharded: bool) -> Array:
    """Return this rank's local sequence slice of ``x`` along ``seq_axis``."""
    if is_sharded:
        return x
    s_ax = seq_axis + x.ndim if seq_axis < 0 else seq_axis
    rank = lax.axis_index(plan.axis_name)
    return lax.dynamic_slice_in_dim(x, rank * plan.local_seq_len, plan.local_seq_len, axis=s_ax)


def _halo_exchange_single(
    x: Array,
    plan: SlidingWindowHaloPlan,
    *,
    seq_axis: int,
    pad_value: int | float = 0,
    mask_oob_value: int | float | None = None,
) -> Array:
    """Prepend left neighbor halo and/or append right neighbor halo along ``seq_axis``."""
    if plan.left_halo == 0 and plan.right_halo == 0:
        return x
    s_ax = seq_axis + x.ndim if seq_axis < 0 else seq_axis
    parts: list[Array] = []
    if plan.left_halo > 0:
        left_tail = lax.slice_in_dim(x, plan.local_seq_len - plan.left_send, plan.local_seq_len, axis=s_ax)
        left_perm = [(i, i + 1) for i in range(plan.sp_size - 1)]
        left_recv = lax.ppermute(left_tail, plan.axis_name, perm=left_perm)
        if mask_oob_value is not None:
            rank = lax.axis_index(plan.axis_name)
            left_recv = jnp.where(rank == 0, jnp.asarray(mask_oob_value, dtype=left_recv.dtype), left_recv)
        if plan.left_pad > 0:
            pad_cfg = [(0, 0)] * x.ndim
            pad_cfg[s_ax] = (plan.left_pad, 0)
            left_recv = jnp.pad(left_recv, pad_cfg, constant_values=pad_value)
        parts.append(left_recv)
    parts.append(x)
    if plan.right_halo > 0:
        right_head = lax.slice_in_dim(x, 0, plan.right_send, axis=s_ax)
        right_perm = [(i + 1, i) for i in range(plan.sp_size - 1)]
        right_recv = lax.ppermute(right_head, plan.axis_name, perm=right_perm)
        if mask_oob_value is not None:
            rank = lax.axis_index(plan.axis_name)
            right_recv = jnp.where(
                rank == plan.sp_size - 1, jnp.asarray(mask_oob_value, dtype=right_recv.dtype), right_recv
            )
        if plan.right_pad > 0:
            pad_cfg = [(0, 0)] * x.ndim
            pad_cfg[s_ax] = (0, plan.right_pad)
            right_recv = jnp.pad(right_recv, pad_cfg, constant_values=pad_value)
        parts.append(right_recv)
    return jnp.concatenate(parts, axis=s_ax)


def halo_exchange_kv_tuple(
    tensors: tuple[Array, ...],
    plan: SlidingWindowHaloPlan,
    *,
    seq_axis: int = 1,
) -> tuple[Array, ...]:
    """Fused neighbor halo exchange for equal-shape KV tensors (falls back per-tensor otherwise)."""
    if not tensors or (plan.left_halo == 0 and plan.right_halo == 0):
        return tensors
    if len(tensors) > 1 and len({(t.shape, t.dtype) for t in tensors}) == 1:
        s_ax = seq_axis + tensors[0].ndim if seq_axis < 0 else seq_axis
        left_recvs: Array | None = None
        right_recvs: Array | None = None
        if plan.left_halo > 0:
            tails = jnp.stack(
                [
                    lax.slice_in_dim(t, plan.local_seq_len - plan.left_send, plan.local_seq_len, axis=s_ax)
                    for t in tensors
                ],
                axis=0,
            )
            left_perm = [(i, i + 1) for i in range(plan.sp_size - 1)]
            left_recvs = lax.ppermute(tails, plan.axis_name, perm=left_perm)
            if plan.left_pad > 0:
                pad_cfg = [(0, 0)] * left_recvs.ndim
                pad_cfg[s_ax + 1] = (plan.left_pad, 0)
                left_recvs = jnp.pad(left_recvs, pad_cfg)
        if plan.right_halo > 0:
            heads = jnp.stack(
                [lax.slice_in_dim(t, 0, plan.right_send, axis=s_ax) for t in tensors],
                axis=0,
            )
            right_perm = [(i + 1, i) for i in range(plan.sp_size - 1)]
            right_recvs = lax.ppermute(heads, plan.axis_name, perm=right_perm)
            if plan.right_pad > 0:
                pad_cfg = [(0, 0)] * right_recvs.ndim
                pad_cfg[s_ax + 1] = (0, plan.right_pad)
                right_recvs = jnp.pad(right_recvs, pad_cfg)
        out: list[Array] = []
        for idx, t in enumerate(tensors):
            parts = []
            if left_recvs is not None:
                parts.append(left_recvs[idx])
            parts.append(t)
            if right_recvs is not None:
                parts.append(right_recvs[idx])
            out.append(jnp.concatenate(parts, axis=s_ax))
        return tuple(out)
    return tuple(_halo_exchange_single(t, plan, seq_axis=seq_axis) for t in tensors)


def halo_exchange_segment_ids(
    q_seg: Array | None,
    kv_seg: Array | None,
    plan: SlidingWindowHaloPlan,
    *,
    batch_size: int,
    q_seg_sharded: bool,
    kv_seg_sharded: bool,
) -> tuple[Array | None, Array | None]:
    """Align query and halo-extended KV segment IDs, masking out-of-bounds rank boundaries with ``-1``."""
    q_loc = (
        _localize_seq_tensor(q_seg.astype(jnp.int32), plan, seq_axis=1, is_sharded=q_seg_sharded)
        if q_seg is not None
        else None
    )
    kv_loc = (
        _localize_seq_tensor(kv_seg.astype(jnp.int32), plan, seq_axis=1, is_sharded=kv_seg_sharded)
        if kv_seg is not None
        else None
    )
    if q_loc is not None and int(q_loc.shape[0]) == 1 and batch_size > 1:
        q_loc = jnp.broadcast_to(q_loc, (batch_size, plan.local_seq_len))
    if kv_loc is not None and int(kv_loc.shape[0]) == 1 and batch_size > 1:
        kv_loc = jnp.broadcast_to(kv_loc, (batch_size, plan.local_seq_len))

    if plan.left_halo == 0 and plan.right_halo == 0:
        return q_loc, kv_loc

    if q_loc is None and kv_loc is None:
        # No explicit segments: construct synthetic boundary-masking IDs with zero communication.
        rank = lax.axis_index(plan.axis_name)
        q_out = jnp.zeros((batch_size, plan.local_seq_len), dtype=jnp.int32)
        parts: list[Array] = []
        if plan.left_halo > 0:
            left_val = jnp.where(rank == 0, jnp.int32(-1), jnp.int32(0))
            left_seg = jnp.full((batch_size, plan.left_send), left_val, dtype=jnp.int32)
            if plan.left_pad > 0:
                left_seg = jnp.concatenate(
                    [jnp.full((batch_size, plan.left_pad), -1, dtype=jnp.int32), left_seg], axis=1
                )
            parts.append(left_seg)
        parts.append(jnp.zeros((batch_size, plan.local_seq_len), dtype=jnp.int32))
        if plan.right_halo > 0:
            right_val = jnp.where(rank == plan.sp_size - 1, jnp.int32(-1), jnp.int32(0))
            right_seg = jnp.full((batch_size, plan.right_send), right_val, dtype=jnp.int32)
            if plan.right_pad > 0:
                right_seg = jnp.concatenate(
                    [right_seg, jnp.full((batch_size, plan.right_pad), -1, dtype=jnp.int32)], axis=1
                )
            parts.append(right_seg)
        return q_out, jnp.concatenate(parts, axis=1)

    if q_loc is None:
        q_loc = kv_loc
    if kv_loc is None:
        kv_loc = q_loc
    assert kv_loc is not None
    kv_ext = _halo_exchange_single(kv_loc, plan, seq_axis=1, pad_value=-1, mask_oob_value=-1)
    return q_loc, kv_ext


class RelativeBiasAttention(Kernel[RelativeBiasAttentionConfig, Array]):
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention kernel.

    Dispatches between the TPU Pallas near-window + far-SplashAttention kernel
    and the cross-platform bounded-memory tiled XLA fallback registered under
    ``"relative_bias_attention"``.
    """

    def __init__(self):
        """Initialize the relative-bias attention kernel."""
        super().__init__(op_id="relative_bias_attention")

    def get_impl(self, cfg: RelativeBiasAttentionConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        platform = detect_platform("relative_bias_attention", cfg.platform, prefer_pallas=True)
        return kernel_registry.get("relative_bias_attention", platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: (
            Float[Array, "sb sq sh ns"] | Float[Array, "sb sq sh"] | Float[Array, "sh ns"] | Float[Array, "ns"] | None
        ) = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        attention_mask: Bool[Array, "mb mh mq mk"] | Bool[Array, "mb mq mk"] | Bool[Array, "mb mk"] | None = None,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        q_offset: int = 0,
        *,
        cfg: RelativeBiasAttentionConfig,
    ) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
        """Execute relative-bias attention with the resolved backend."""
        cfg_backend = getattr(cfg, "backend", Backend.ANY)
        if platform is not None:
            cfg = RelativeBiasAttentionConfig(
                fwd_params=getattr(cfg, "fwd_params", None),
                bwd_params=getattr(cfg, "bwd_params", None),
                q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
                kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 512)),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            key=key,
            value=value,
            rel_states=rel_states,
            rel_proj=rel_proj,
            softmax_aux=softmax_aux,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            attention_mask=attention_mask,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            precision=precision,
            fwd_params=getattr(cfg, "fwd_params", None),
            bwd_params=getattr(cfg, "bwd_params", None),
            q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
            kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 512)),
            q_offset=q_offset,
        )

    def heuristic_cfg(self, inv: Invocation[RelativeBiasAttentionConfig, Array] | None) -> RelativeBiasAttentionConfig:
        """Return default heuristic configuration."""
        del inv
        return RelativeBiasAttentionConfig(
            fwd_params=FwdParams(q_blocksize=512, kv_blocksize=512),
            bwd_params=BwdParams(q_blocksize=512, kv_blocksize=512),
            q_chunk_size=512,
            kv_chunk_size=512,
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[RelativeBiasAttentionConfig, Array]):
        """Return candidate configurations for optional autotuning."""
        return [
            self.heuristic_cfg(inv),
            RelativeBiasAttentionConfig(
                fwd_params=FwdParams(q_blocksize=1024, kv_blocksize=1024),
                bwd_params=BwdParams(q_blocksize=1024, kv_blocksize=512),
                q_chunk_size=512,
                kv_chunk_size=512,
                platform="auto",
                backend="any",
            ),
        ]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Array | None = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        attention_mask: Array | None = None,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        q_offset: int = 0,
        *,
        cfg: RelativeBiasAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a differentiable ``shard_map`` wrapper supporting TP + SP (halo exchange or Ulysses).

        Optional non-``None`` array operands ride after ``(query, key, value)``
        in the exact order ``(rel_states, rel_proj, softmax_aux, q_segment_ids,
        kv_segment_ids, q_positions, kv_positions, attention_mask)``, with one
        entry in ``in_specs`` per supplied operand.

        When ``sequence_axis_name`` shards the sequence axis (dim 1 in BTHD)
        with mesh size ``> 1``:

        - **Sliding-window halo exchange**: when ``sliding_window`` bounds each
          query within one neighbor shard (``w_left <= local_seq_len`` and, for
          non-causal attention, ``w_right <= local_seq_len``) with contiguous
          implicit positions (``q_positions is None`` and ``kv_positions is None``)
          and sequence-sharded KV, keeps all heads local and exchanges only the
          boundary KV (and segment) halo via open-chain ``lax.ppermute``.
        - **Ulysses ``all_to_all`` fallback**: for full attention or windows
          exceeding ``local_seq_len``, executes single-pass Ulysses
          ``all_to_all`` swapping ``(seq <-> head)`` across ``query``,
          ``rel_states``, per-token ``softmax_aux``, and ``(key, value)`` while
          keeping ``rel_proj`` replicated and gathering sequence metadata.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        optional_values = {
            "rel_states": rel_states,
            "rel_proj": rel_proj,
            "softmax_aux": softmax_aux,
            "q_segment_ids": q_segment_ids,
            "kv_segment_ids": kv_segment_ids,
            "q_positions": q_positions,
            "kv_positions": kv_positions,
            "attention_mask": attention_mask,
        }
        extras = [(name, optional_values[name]) for name in _OPTIONAL_ARRAY_FIELDS if optional_values[name] is not None]
        n_operands = 3 + len(extras)
        if len(in_specs) != n_operands:
            raise ValueError(
                f"in_specs must have {n_operands} entries for (query, key, value) + {[n for n, _ in extras]}, "
                f"got {len(in_specs)}."
            )
        extra_names = tuple(name for name, _ in extras)
        extra_specs = tuple(in_specs[3:])
        active_cfg = cfg or self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = RelativeBiasAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "relative_bias_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        k_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 1, sequence_axis_name)
        v_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 1, sequence_axis_name)

        halo_plan: SlidingWindowHaloPlan | None = None
        plan = None
        local_q_heads = 0
        local_kv_heads = 0
        global_q_len = int(query.shape[1])
        if use_sp:
            assert sequence_axis_name is not None
            if int(q_offset) != 0:
                raise ValueError(
                    f"relative_bias_attention does not accept explicit q_offset={q_offset} when sequence parallelism "
                    f"is active along {sequence_axis_name!r}."
                )
            if not spec_uses_axis(out_specs, 1, sequence_axis_name):
                raise ValueError(
                    f"relative_bias_attention sequence-parallel execution requires out_specs[1] to shard on "
                    f"{sequence_axis_name!r}, got {out_specs}."
                )
            if attention_mask is not None:
                raise ValueError(
                    "relative_bias_attention sequence parallelism does not support dense attention_mask; "
                    "pass q_segment_ids/kv_segment_ids instead."
                )

            if (
                k_seq_sharded
                and v_seq_sharded
                and global_q_len == int(key.shape[1])
                and global_q_len % sp_size == 0
                and q_positions is None
                and kv_positions is None
            ):
                local_q_len = global_q_len // sp_size
                resolved_plat = detect_platform(
                    "relative_bias_attention",
                    platform or active_cfg.platform,
                    prefer_pallas=True,
                )
                use_pallas_align = (
                    resolved_plat == Platform.PALLAS
                    and bool(causal)
                    and local_q_len >= 128
                    and int(query.shape[3]) == int(value.shape[3])
                )
                halo_plan = plan_sliding_window_halo(
                    local_seq_len=local_q_len,
                    sliding_window=sliding_window,
                    sp_size=sp_size,
                    axis_name=sequence_axis_name,
                    causal=causal,
                    left_align=128 if use_pallas_align else 1,
                )

            if halo_plan is None:
                local_q_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
                local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)
                plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sequence_axis_name)
                if plan is None:
                    raise ValueError(
                        "relative_bias_attention Ulysses sequence parallelism requires local query heads "
                        f"({local_q_heads}) to be divisible by {sequence_axis_name!r} size ({sp_size}) and by "
                        f"local KV heads ({local_kv_heads}) when sliding-window halo exchange is ineligible."
                    )

        def _wrapper(q, k, v, *rest):
            raw_extras = dict(zip(extra_names, rest, strict=True))
            if not use_sp:
                return self.run(
                    query=q,
                    key=k,
                    value=v,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    sliding_window=sliding_window,
                    precision=precision,
                    platform=platform,
                    q_offset=q_offset,
                    cfg=active_cfg,
                    **raw_extras,
                )

            assert sequence_axis_name is not None
            raw_specs = dict(zip(extra_names, extra_specs, strict=True))

            if halo_plan is not None:
                k_h, v_h = halo_exchange_kv_tuple((k, v), halo_plan, seq_axis=1)
                sp_extras = dict(raw_extras)

                rs_h = raw_extras.get("rel_states")
                if rs_h is not None:
                    sp_extras["rel_states"] = _localize_seq_tensor(
                        rs_h,
                        halo_plan,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["rel_states"], 1, sequence_axis_name),
                    )

                aux_h = raw_extras.get("softmax_aux")
                if aux_h is not None and aux_h.ndim in (3, 4):
                    aux_sharded = spec_uses_axis(raw_specs["softmax_aux"], 1, sequence_axis_name)
                    if not aux_sharded and int(aux_h.shape[1]) == global_q_len:
                        sp_extras["softmax_aux"] = _localize_seq_tensor(aux_h, halo_plan, seq_axis=1, is_sharded=False)

                q_seg_h, kv_seg_h = halo_exchange_segment_ids(
                    raw_extras.get("q_segment_ids"),
                    raw_extras.get("kv_segment_ids"),
                    halo_plan,
                    batch_size=int(q.shape[0]),
                    q_seg_sharded=(
                        spec_uses_axis(raw_specs["q_segment_ids"], 1, sequence_axis_name)
                        if "q_segment_ids" in raw_specs
                        else False
                    ),
                    kv_seg_sharded=(
                        spec_uses_axis(raw_specs["kv_segment_ids"], 1, sequence_axis_name)
                        if "kv_segment_ids" in raw_specs
                        else False
                    ),
                )
                sp_extras["q_segment_ids"] = q_seg_h
                sp_extras["kv_segment_ids"] = kv_seg_h

                return self.run(
                    query=q,
                    key=k_h,
                    value=v_h,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    sliding_window=sliding_window,
                    precision=precision,
                    platform=platform,
                    q_offset=halo_plan.left_halo,
                    cfg=active_cfg,
                    **sp_extras,
                )

            assert plan is not None

            q_u = ulysses_to_full_seq(q, sequence_axis_name, seq_axis=1, head_axis=2)
            k_u, v_u = ulysses_secondary_tuple_to_full_seq(
                (k, v),
                plan,
                seq_axis=1,
                head_axis=2,
                is_seq_sharded=(k_seq_sharded, v_seq_sharded),
            )

            rs_u = raw_extras.get("rel_states")
            if rs_u is not None:
                rs_spec = raw_specs["rel_states"]
                if spec_uses_axis(rs_spec, 1, sequence_axis_name):
                    rs_u = ulysses_to_full_seq(rs_u, sequence_axis_name, seq_axis=1, head_axis=2)
                else:
                    rs_u = slice_heads_for_rank(rs_u, sequence_axis_name, head_axis=2, sp_size=sp_size)

            aux_u = raw_extras.get("softmax_aux")
            if aux_u is not None:
                aux_spec = raw_specs["softmax_aux"]
                if aux_u.ndim in (3, 4):
                    aux_seq_sharded = spec_uses_axis(aux_spec, 1, sequence_axis_name)
                    h_dim = aux_u.shape[2]
                    if aux_seq_sharded:
                        if h_dim == local_q_heads:
                            aux_u = ulysses_to_full_seq(aux_u, sequence_axis_name, seq_axis=1, head_axis=2)
                        elif h_dim == 1:
                            aux_u = gather_sequence_metadata(aux_u, sequence_axis_name, seq_axis=1, is_sharded=True)
                        elif h_dim == local_kv_heads:
                            aux_u = ulysses_secondary_to_full_seq(
                                aux_u, plan, seq_axis=1, head_axis=2, is_seq_sharded=True
                            )
                    elif h_dim == local_q_heads:
                        aux_u = slice_heads_for_rank(aux_u, sequence_axis_name, head_axis=2, sp_size=sp_size)
                    elif h_dim == local_kv_heads and local_kv_heads > 1:
                        aux_u = ulysses_secondary_to_full_seq(aux_u, plan, seq_axis=1, head_axis=2, is_seq_sharded=False)
                elif aux_u.ndim in (1, 2):
                    if aux_u.shape[0] == local_q_heads:
                        aux_u = slice_heads_for_rank(aux_u, sequence_axis_name, head_axis=0, sp_size=sp_size)
                    elif aux_u.ndim == 2 and aux_u.shape[0] == local_kv_heads and local_kv_heads > 1:
                        aux_u = ulysses_secondary_to_full_seq(
                            aux_u[None, None, ...],
                            plan,
                            seq_axis=1,
                            head_axis=2,
                            is_seq_sharded=False,
                        )[0, 0]

            sp_extras = dict(raw_extras)
            if "rel_states" in sp_extras:
                sp_extras["rel_states"] = rs_u
            if "softmax_aux" in sp_extras:
                sp_extras["softmax_aux"] = aux_u
            for meta_key in ("q_segment_ids", "kv_segment_ids", "q_positions", "kv_positions"):
                if meta_key in sp_extras:
                    meta_spec = raw_specs[meta_key]
                    sp_extras[meta_key] = gather_sequence_metadata(
                        sp_extras[meta_key],
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(meta_spec, 1, sequence_axis_name),
                    )

            out_u = self.run(
                query=q_u,
                key=k_u,
                value=v_u,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                precision=precision,
                platform=platform,
                cfg=active_cfg,
                **sp_extras,
            )
            return ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2)

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (query, key, value, *(val for _, val in extras))
        return shard_map_fn, call_args


_relative_bias_attention_executor: Executor[RelativeBiasAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=2, iters=10),
        persistent=PersistentCache("relative-bias-attention", cfg_type=RelativeBiasAttentionConfig),
    )
)


def relative_bias_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: (
        Float[Array, "sb sq sh ns"] | Float[Array, "sb sq sh"] | Float[Array, "sh ns"] | Float[Array, "ns"] | None
    ) = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    attention_mask: Bool[Array, "mb mh mq mk"] | Bool[Array, "mb mq mk"] | Bool[Array, "mb mk"] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    kv_chunk_size: int | None = None,
    q_offset: int = 0,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RelativeBiasAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Compute tiled attention with low-rank bounded relative bias and optional per-token sinks.

    Args:
        query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        rel_states: Optional low-rank query relative states ``[batch, q_len, num_q_heads, d_rel]``.
        rel_proj: Optional distance projection ``[d_rel, rel_extent]``.
        softmax_aux: Optional 1-D, 2-D, 3-D, or 4-D attention sink logits.
        q_segment_ids: Optional query segment IDs ``[batch, q_len]`` (negative = padding).
        kv_segment_ids: Optional KV segment IDs ``[batch, kv_len]`` (negative = padding).
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional KV positions ``[batch, kv_len]``.
        attention_mask: Optional explicit boolean mask.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Apply causal masking ``kv_pos <= q_pos``. Defaults to ``True``.
        sliding_window: Optional HF window size ``W`` or ``(left, right)`` inclusive bounds.
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Query tile size for bounded-memory tiled XLA fallback.
        kv_chunk_size: KV tile size for bounded-memory tiled XLA fallback.
        q_offset: Non-negative position offset applied to implicit contiguous query
            positions when ``q_positions`` is ``None`` (must be ``0`` when
            ``sequence_axis_name`` SP is active).
        platform: Optional backend override (``"pallas"``, ``"xla"``, ...).
        cfg: Optional :class:`RelativeBiasAttentionConfig`.
        mesh: Optional JAX device mesh for ``shard_map`` execution.
        in_specs: Partition specs matching ``(query, key, value, *optional_non_none)``.
        out_specs: Output partition spec.
        sequence_axis_name: Optional mesh axis name for sequence parallelism
            (neighbor halo exchange for sliding-window layers, Ulysses ``all_to_all``
            fallback otherwise) when inputs are sharded along sequence dim 1.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
    """
    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    base = cfg if cfg is not None else RelativeBiasAttentionConfig(platform=platform or "auto", backend="any")
    resolved_cfg = RelativeBiasAttentionConfig(
        fwd_params=base.fwd_params,
        bwd_params=base.bwd_params,
        q_chunk_size=int(q_chunk_size) if q_chunk_size is not None else int(getattr(base, "q_chunk_size", 512)),
        kv_chunk_size=int(kv_chunk_size) if kv_chunk_size is not None else int(getattr(base, "kv_chunk_size", 512)),
        platform=platform or base.platform,
        backend=Backend.ANY if platform == "xla" else base.backend,
    )
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _relative_bias_attention_executor(
        RelativeBiasAttention(),
        query=query,
        key=key,
        value=value,
        rel_states=rel_states,
        rel_proj=rel_proj,
        softmax_aux=softmax_aux,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        precision=precision,
        q_offset=q_offset,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=resolved_cfg,
        **sp_kwargs,
    )
