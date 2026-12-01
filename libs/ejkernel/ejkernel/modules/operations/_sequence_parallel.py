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

"""Shared DeepSpeed-Ulysses sequence-parallelism helpers for ``shard_map`` ops.

Provides zero-duplication primitives to swap sequence-sharded tensors into
head-sharded full-sequence tensors via ``jax.lax.all_to_all`` (and minimal-cost
``all_gather`` / ``repeat + all_to_all`` for grouped-head secondary tensors
whose local head count is smaller than or not divisible by the sequence-parallel
axis size), run any existing single-device kernel in one pass, and swap outputs
back to sequence-sharded layout.

All collective transforms are pure ``jax.lax`` primitives, so reverse-mode AD
through ``jax.shard_map`` automatically emits the exact adjoint collectives
(``all_to_all`` transpose, ``psum_scatter`` for gathered tensors, and ``psum``
over unmentioned axes for rank-sliced replicated tensors such as
``initial_state``, ``softmax_aux``, or ``g_gamma``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import numpy as np
from jax import lax
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array

SecondaryMode = Literal["all_to_all", "all_gather", "repeat_all_to_all"]


def _normalize_axis(axis: int, ndim: int) -> int:
    """Normalize a possibly negative axis index against ``ndim``."""
    return axis + ndim if axis < 0 else axis


def axis_part_uses(part: object, axis_name: str | None) -> bool:
    """Return whether one ``PartitionSpec`` entry contains ``axis_name``."""
    if axis_name is None or part is None:
        return False
    if isinstance(part, str):
        return part == axis_name
    if isinstance(part, tuple):
        return axis_name in part
    return False


def spec_axis_names(spec: PartitionSpec | None, axis_index: int) -> tuple[str, ...]:
    """Return mesh axis names appearing at ``spec[axis_index]``."""
    if spec is None or axis_index < 0 or len(spec) <= axis_index:
        return ()
    part = spec[axis_index]
    if part is None:
        return ()
    if isinstance(part, tuple):
        return tuple(p for p in part if p is not None)
    return (part,)


def spec_uses_axis(spec: PartitionSpec | None, axis_index: int, axis_name: str | None) -> bool:
    """Return whether ``spec[axis_index]`` shards along ``axis_name``."""
    if spec is None or axis_name is None or axis_index < 0 or len(spec) <= axis_index:
        return False
    return axis_part_uses(spec[axis_index], axis_name)


def mesh_axis_size(mesh: Mesh | None, axis_name: str | None) -> int:
    """Return the size of ``axis_name`` in ``mesh``, or ``1`` if unset/absent."""
    if mesh is None or axis_name is None:
        return 1
    return int(dict(getattr(mesh, "shape", {})).get(axis_name, 1))


def spec_axis_shard_factor(mesh: Mesh | None, spec: PartitionSpec | None, axis_index: int) -> int:
    """Return total shard factor induced by ``spec[axis_index]`` on ``mesh``."""
    if mesh is None:
        return 1
    mesh_shape = dict(getattr(mesh, "shape", {}))
    factor = 1
    for name in spec_axis_names(spec, axis_index):
        factor *= int(mesh_shape.get(name, 1))
    return factor


def active_sharded_axes(mesh: Mesh | None, spec: PartitionSpec | None, axis_index: int) -> list[str]:
    """Return mesh axis names sharding ``spec[axis_index]`` whose mesh size > 1."""
    if mesh is None:
        return []
    mesh_shape = dict(getattr(mesh, "shape", {}))
    return [name for name in spec_axis_names(spec, axis_index) if int(mesh_shape.get(name, 1)) > 1]


def is_sequence_sharded(
    mesh: Mesh | None,
    spec: PartitionSpec | None,
    seq_axis: int,
    sequence_axis_name: str | None,
) -> tuple[bool, int]:
    """Return ``(active, sp_size)`` for ``sequence_axis_name`` on ``spec[seq_axis]``."""
    sp_size = mesh_axis_size(mesh, sequence_axis_name)
    active = sp_size > 1 and spec_uses_axis(spec, seq_axis, sequence_axis_name)
    return active, sp_size


def validate_sequence_sharding(
    op_name: str,
    mesh: Mesh | None,
    spec: PartitionSpec | None,
    seq_axis: int,
    sequence_axis_name: str | None,
) -> tuple[bool, int]:
    """Validate sequence-axis sharding for a ``shard_map`` wrapper.

    Returns ``(use_sequence_parallel, sp_size)``. Raises ``ValueError`` if the
    input's sequence axis is sharded across a mesh axis of size > 1 that is not
    handled by ``sequence_axis_name``, preventing silently wrong per-shard
    results under ``check_vma=False``.
    """
    active, sp_size = is_sequence_sharded(mesh, spec, seq_axis, sequence_axis_name)
    mesh_shape = dict(getattr(mesh, "shape", {})) if mesh is not None else {}
    sharded = active_sharded_axes(mesh, spec, seq_axis)
    if not active:
        if sharded:
            raise ValueError(
                f"{op_name} received sequence-sharded inputs (seq dim {seq_axis} sharded on {sharded} with sizes "
                f"{[int(mesh_shape[p]) for p in sharded]}) but the sequence-parallel path is inactive "
                f"(sequence_axis_name={sequence_axis_name!r}). Set sequence_axis_name to the mesh axis the "
                "sequence is sharded on, or replicate the sequence dimension."
            )
        return False, 1

    extra = [axis for axis in sharded if axis != sequence_axis_name]
    if extra:
        raise ValueError(
            f"{op_name} sequence dimension {seq_axis} is sharded on multiple active axes {sharded}; "
            f"sequence_axis_name={sequence_axis_name!r} leaves {extra} unhandled."
        )
    return True, sp_size


def local_head_count(
    global_heads: int,
    mesh: Mesh | None,
    spec: PartitionSpec | None,
    head_axis: int,
) -> int:
    """Compute shard-local head count from global head count and head-axis spec."""
    factor = spec_axis_shard_factor(mesh, spec, head_axis)
    if factor <= 0 or global_heads % factor != 0:
        raise ValueError(f"Global head count {global_heads} is not divisible by head-axis shard factor {factor}.")
    return int(global_heads) // factor


@dataclasses.dataclass(frozen=True)
class UlyssesPlan:
    """Resolved Ulysses ``all_to_all`` head-sharding plan for one operation call.

    In standard attention/GQA, ``primary`` refers to query/output heads and
    ``secondary`` refers to KV heads (``primary % secondary == 0``). In grouped
    Gated Delta Rule, ``primary`` refers to value/beta/decay heads and
    ``secondary`` refers to query/key heads (``primary % secondary == 0``).

    Whenever ``sp_size`` divides ``primary_heads_local`` and
    ``secondary_heads_local`` divides ``primary_heads_local``, the minimal
    exact secondary head transfer is guaranteed to preserve the global grouped
    head mapping:

    - ``"all_to_all"``: ``secondary_heads_local % sp_size == 0`` (zero
      replication; both primary and secondary swap via ``all_to_all``).
    - ``"all_gather"``: ``secondary_heads_local == 1`` (single local KV/QK head
      gathered directly across ``sp`` along ``seq_axis`` without repeating).
    - ``"repeat_all_to_all"``: ``1 < secondary_heads_local`` and not divisible
      by ``sp_size``; repeat by ``secondary_repeat = sp_size // gcd(secondary,
      sp_size)`` (which always divides ``primary // secondary``) then swap via
      ``all_to_all``.
    """

    axis_name: str
    sp_size: int
    primary_heads_local: int
    secondary_heads_local: int
    primary_heads_sub: int
    secondary_mode: SecondaryMode
    secondary_repeat: int
    secondary_heads_sub: int


def plan_ulysses_heads(
    primary_heads_local: int,
    secondary_heads_local: int | None,
    sp_size: int,
    axis_name: str,
) -> UlyssesPlan | None:
    """Build an exact :class:`UlyssesPlan`, or return ``None`` if ineligible."""
    if sp_size <= 1 or primary_heads_local < sp_size or primary_heads_local % sp_size != 0:
        return None
    sec_local = primary_heads_local if secondary_heads_local is None else int(secondary_heads_local)
    if sec_local <= 0 or primary_heads_local % sec_local != 0:
        return None

    primary_sub = primary_heads_local // sp_size
    if sec_local % sp_size == 0:
        return UlyssesPlan(
            axis_name=axis_name,
            sp_size=sp_size,
            primary_heads_local=primary_heads_local,
            secondary_heads_local=sec_local,
            primary_heads_sub=primary_sub,
            secondary_mode="all_to_all",
            secondary_repeat=1,
            secondary_heads_sub=sec_local // sp_size,
        )
    if sec_local == 1:
        return UlyssesPlan(
            axis_name=axis_name,
            sp_size=sp_size,
            primary_heads_local=primary_heads_local,
            secondary_heads_local=1,
            primary_heads_sub=primary_sub,
            secondary_mode="all_gather",
            secondary_repeat=1,
            secondary_heads_sub=1,
        )

    rep = sp_size // math.gcd(sec_local, sp_size)
    lcm_heads = sec_local * rep
    if primary_heads_local % lcm_heads != 0:
        return None
    return UlyssesPlan(
        axis_name=axis_name,
        sp_size=sp_size,
        primary_heads_local=primary_heads_local,
        secondary_heads_local=sec_local,
        primary_heads_sub=primary_sub,
        secondary_mode="repeat_all_to_all",
        secondary_repeat=rep,
        secondary_heads_sub=lcm_heads // sp_size,
    )


def ulysses_to_full_seq(
    x: Array,
    axis_name: str,
    *,
    seq_axis: int,
    head_axis: int,
) -> Array:
    """Swap a sequence-sharded tensor to full-sequence / head-sub-sharded layout."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    return lax.all_to_all(x, axis_name, split_axis=h_ax, concat_axis=s_ax, tiled=True)


def ulysses_to_sharded_seq(
    x: Array,
    axis_name: str,
    *,
    seq_axis: int,
    head_axis: int,
) -> Array:
    """Swap a full-sequence / head-sub-sharded tensor back to sequence-sharded layout."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    return lax.all_to_all(x, axis_name, split_axis=s_ax, concat_axis=h_ax, tiled=True)


def slice_heads_for_rank(
    x: Array | None,
    axis_name: str,
    *,
    head_axis: int,
    sp_size: int,
) -> Array | None:
    """Slice a replicated-across-``sp`` tensor along ``head_axis`` for this rank."""
    if x is None:
        return None
    h_ax = _normalize_axis(head_axis, x.ndim)
    h_sub = x.shape[h_ax] // sp_size
    rank = lax.axis_index(axis_name)
    return lax.dynamic_slice_in_dim(x, rank * h_sub, h_sub, axis=h_ax)


def gather_heads_across_sp(
    x: Array,
    axis_name: str,
    *,
    head_axis: int,
) -> Array:
    """Gather a per-rank head-sliced tensor across ``sp`` into full local heads."""
    h_ax = _normalize_axis(head_axis, x.ndim)
    return lax.all_gather(x, axis_name, axis=h_ax, tiled=True)


def ulysses_secondary_to_full_seq(
    x: Array,
    plan: UlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
    is_seq_sharded: bool = True,
) -> Array:
    """Transform a secondary grouped-head tensor (KV in GQA or QK in GDR) to full sequence."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    if is_seq_sharded:
        if plan.secondary_mode == "all_to_all":
            return lax.all_to_all(x, plan.axis_name, split_axis=h_ax, concat_axis=s_ax, tiled=True)
        if plan.secondary_mode == "all_gather":
            return lax.all_gather(x, plan.axis_name, axis=s_ax, tiled=True)
        x_rep = jnp.repeat(x, plan.secondary_repeat, axis=h_ax)
        return lax.all_to_all(x_rep, plan.axis_name, split_axis=h_ax, concat_axis=s_ax, tiled=True)

    # Sequence dimension is already full length (e.g., cross-attention or prefix cache);
    # only align the head dimension to this rank's Ulysses head slice.
    if plan.secondary_mode == "all_to_all":
        sliced = slice_heads_for_rank(x, plan.axis_name, head_axis=h_ax, sp_size=plan.sp_size)
        assert sliced is not None
        return sliced
    if plan.secondary_mode == "all_gather":
        return x
    x_rep = jnp.repeat(x, plan.secondary_repeat, axis=h_ax)
    sliced = slice_heads_for_rank(x_rep, plan.axis_name, head_axis=h_ax, sp_size=plan.sp_size)
    assert sliced is not None
    return sliced


def ulysses_secondary_tuple_to_full_seq(
    tensors: tuple[Array, ...],
    plan: UlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
    is_seq_sharded: tuple[bool, ...] | bool = True,
) -> tuple[Array, ...]:
    """Fused multi-tensor Ulysses transform for equal-shape secondary tensors (e.g. K, V).

    When all tensors are sequence-sharded and share identical shape and dtype,
    packs them along a leading axis so XLA executes a single collective launch
    in forward (and a single adjoint collective in backward) instead of one per
    tensor. Falls back cleanly to per-tensor calls when shapes, dtypes, or
    sharding flags differ.
    """
    if not tensors:
        return ()
    sharded_flags = (is_seq_sharded,) * len(tensors) if isinstance(is_seq_sharded, bool) else tuple(is_seq_sharded)
    if (
        len(tensors) > 1
        and plan.secondary_mode == "all_gather"
        and all(sharded_flags)
        and len({(t.shape, t.dtype) for t in tensors}) == 1
    ):
        s_ax = _normalize_axis(seq_axis, tensors[0].ndim) + 1
        packed = jnp.stack(tensors, axis=0)
        packed_u = lax.all_gather(packed, plan.axis_name, axis=s_ax, tiled=True)
        return tuple(packed_u[i] for i in range(len(tensors)))

    return tuple(
        ulysses_secondary_to_full_seq(t, plan, seq_axis=seq_axis, head_axis=head_axis, is_seq_sharded=flag)
        for t, flag in zip(tensors, sharded_flags, strict=True)
    )


@dataclasses.dataclass(frozen=True)
class HybridUlyssesPlan:
    """Hybrid Ulysses (head-split ``sp_h``) x Zigzag Q-Shard (``sp_q``) plan.

    Generalizes :class:`UlyssesPlan` to arbitrary ``sp_size`` that does not
    divide ``primary_heads_local`` (e.g. ``Hq_local=6, Hkv_local=1, sp=4`` ->
    ``sp_h=2, sp_q=2``):

    - Ranks are partitioned into ``sp_q`` zigzag-balanced groups ``q_groups`` of
      size ``sp_h``. When ``sp_h`` is even, symmetric chunk pairs
      ``(m, sp - 1 - m)`` are assigned to each group so every group executes
      identical causal attention FLOPs with a single ``sp_h``-way
      ``all_to_all`` and zero extra permutation collectives.
    - When ``sp_h == 1`` and ``use_half_swap`` is enabled, each rank swaps its
      second Q half with rank ``sp - 1 - r`` via one ``ppermute`` for exact
      50/50 causal balance across all ``sp`` ranks.
    - KV tensors are gathered to full natural sequence order ``[0..T-1]`` with
      head-slice count ``secondary_heads_sub`` (a single fused ``all_gather``
      when ``secondary_mode == "all_gather"``, or ``all_to_all(q_groups)`` +
      ``all_gather(h_groups)`` + static unpermute otherwise).
    """

    axis_name: str
    sp_size: int
    sp_h: int
    sp_q: int
    primary_heads_local: int
    secondary_heads_local: int
    primary_heads_sub: int
    secondary_mode: SecondaryMode
    secondary_repeat: int
    secondary_heads_sub: int
    q_groups: tuple[tuple[int, ...], ...]
    h_groups: tuple[tuple[int, ...], ...]
    rank_to_q_group: tuple[int, ...]
    rank_to_h_idx: tuple[int, ...]
    use_half_swap: bool


def plan_hybrid_ulysses_heads(
    primary_heads_local: int,
    secondary_heads_local: int | None,
    sp_size: int,
    axis_name: str,
    *,
    allow_half_swap: bool = True,
) -> HybridUlyssesPlan | None:
    """Build a :class:`HybridUlyssesPlan` for any ``sp_size > 1``."""
    if sp_size <= 1 or primary_heads_local <= 0:
        return None
    sec_local = primary_heads_local if secondary_heads_local is None else int(secondary_heads_local)
    if sec_local <= 0 or primary_heads_local % sec_local != 0:
        return None

    sp_h = math.gcd(primary_heads_local, sp_size)
    sp_q = sp_size // sp_h
    primary_sub = primary_heads_local // sp_h

    if sp_h == 1 or sec_local == 1:
        sec_mode: SecondaryMode = "all_gather"
        sec_rep = 1
        sec_sub = sec_local
    elif sec_local % sp_h == 0:
        sec_mode = "all_to_all"
        sec_rep = 1
        sec_sub = sec_local // sp_h
    else:
        sec_rep = sp_h // math.gcd(sec_local, sp_h)
        lcm_heads = sec_local * sec_rep
        if primary_heads_local % lcm_heads != 0:
            return None
        sec_mode = "repeat_all_to_all"
        sec_sub = lcm_heads // sp_h

    use_half_swap = False
    if sp_q == 1:
        q_groups = (tuple(range(sp_size)),)
    elif sp_h == 1:
        q_groups = tuple((r,) for r in range(sp_size))
        use_half_swap = bool(allow_half_swap)
    elif sp_h % 2 == 0:
        # Pair symmetric chunks (m, sp-1-m) so every group has identical causal FLOPs.
        pairs = [(m, sp_size - 1 - m) for m in range(sp_size // 2)]
        pairs_per_group = sp_h // 2
        groups_list: list[tuple[int, ...]] = []
        for g in range(sp_q):
            ranks: list[int] = []
            for p_idx in range(pairs_per_group):
                a, b = pairs[g + p_idx * sp_q]
                ranks.extend((a, b))
            groups_list.append(tuple(sorted(ranks)))
        q_groups = tuple(groups_list)
    else:
        # General odd sp_h > 1: snake assignment balances causal load across groups.
        buckets: list[list[int]] = [[] for _ in range(sp_q)]
        for r in range(sp_size):
            band, pos = divmod(r, sp_q)
            g = pos if (band % 2 == 0) else (sp_q - 1 - pos)
            buckets[g].append(r)
        q_groups = tuple(tuple(sorted(b)) for b in buckets)

    h_groups = tuple(tuple(q_groups[g][h] for g in range(sp_q)) for h in range(sp_h))
    rank_to_q_group_list = [0] * sp_size
    rank_to_h_idx_list = [0] * sp_size
    for g, grp in enumerate(q_groups):
        for h, r in enumerate(grp):
            rank_to_q_group_list[r] = g
            rank_to_h_idx_list[r] = h

    return HybridUlyssesPlan(
        axis_name=axis_name,
        sp_size=sp_size,
        sp_h=sp_h,
        sp_q=sp_q,
        primary_heads_local=primary_heads_local,
        secondary_heads_local=sec_local,
        primary_heads_sub=primary_sub,
        secondary_mode=sec_mode,
        secondary_repeat=sec_rep,
        secondary_heads_sub=sec_sub,
        q_groups=q_groups,
        h_groups=h_groups,
        rank_to_q_group=tuple(rank_to_q_group_list),
        rank_to_h_idx=tuple(rank_to_h_idx_list),
        use_half_swap=use_half_swap,
    )


def hybrid_chunk_len_divisor(plan: HybridUlyssesPlan) -> int:
    """Return the number of contiguous Q chunks partitioning ``total_seq_len``."""
    return 2 * plan.sp_size if plan.use_half_swap else plan.sp_size


def resolve_splash_block_size(
    seq_len: int,
    requested: int | None = None,
    *,
    default_cap: int = 512,
) -> int | None:
    """Return a SplashAttention-compatible block size (multiple of 128 dividing ``seq_len``), or ``None``.

    Tries ``(1024, 512, 256, 128)`` (or honors ``requested`` directly when it is a
    multiple of 128 dividing ``seq_len``) so non-power-of-two multiples of 128/256
    (e.g. ``384``, ``640``, ``768``, ``1280``) never pick an indivisible tile.
    """
    if requested is not None:
        req = int(requested)
        if req < 128 or req % 128 != 0:
            return None
        if seq_len % req == 0:
            return req
        cap = req
    else:
        cap = default_cap
    for blk in (1024, 512, 256, 128):
        if blk <= cap and seq_len % blk == 0:
            return blk
    return None


def resolve_pallas_hybrid_plan(
    local_q_heads: int,
    local_kv_heads: int | None,
    sp_size: int,
    axis_name: str,
    *,
    total_q_len: int,
    total_kv_len: int,
    head_dim_qk: int,
    head_dim_v: int | None = None,
) -> tuple[HybridUlyssesPlan, np.ndarray, int] | None:
    """Resolve a TPU Pallas SplashAttention-aligned ``(plan, q_sequences, chunk_len)``.

    Prefers exact 50/50 zigzag load balancing (even ``sp_h`` symmetric pairs, or
    ``sp_h == 1`` half-swap when ``total_q_len // (2 * sp_size)`` is 128-aligned)
    and returns ``None`` if SplashAttention block alignment cannot be satisfied.
    """
    v_dim = head_dim_qk if head_dim_v is None else int(head_dim_v)
    if total_q_len != total_kv_len or head_dim_qk < 128 or head_dim_qk % 128 != 0 or v_dim < 128 or v_dim % 128 != 0:
        return None
    for allow_half_swap in (True, False):
        plan = plan_hybrid_ulysses_heads(
            local_q_heads,
            local_kv_heads,
            sp_size,
            axis_name,
            allow_half_swap=allow_half_swap,
        )
        if plan is None:
            continue
        div = hybrid_chunk_len_divisor(plan)
        if total_q_len % div != 0 or total_q_len % plan.sp_q != 0:
            continue
        chunk_len = total_q_len // div
        q_sub = total_q_len // plan.sp_q
        if chunk_len >= 128 and chunk_len % 128 == 0 and q_sub >= 128 and q_sub % 128 == 0:
            return plan, build_hybrid_q_sequences(total_q_len, plan), chunk_len
    return None


def build_hybrid_q_sequences(total_seq_len: int, plan: HybridUlyssesPlan) -> np.ndarray:
    """Build concatenated ``int32[total_seq_len]`` global Q positions for all ``sp_q`` groups.

    Slice ``[g * (total_seq_len // sp_q) : (g + 1) * (total_seq_len // sp_q)]``
    contains the exact global token positions processed by ranks in Q-group ``g``.
    """
    if plan.use_half_swap:
        half_len = total_seq_len // (2 * plan.sp_size)
        if half_len * 2 * plan.sp_size != total_seq_len:
            raise ValueError(f"total_seq_len ({total_seq_len}) must be divisible by 2 * sp_size ({2 * plan.sp_size}).")
        parts: list[np.ndarray] = []
        for r in range(plan.sp_size):
            first_idx = 2 * r
            second_idx = 2 * (plan.sp_size - 1 - r) + 1
            parts.append(np.arange(first_idx * half_len, (first_idx + 1) * half_len, dtype=np.int32))
            parts.append(np.arange(second_idx * half_len, (second_idx + 1) * half_len, dtype=np.int32))
        return np.concatenate(parts, axis=0)

    chunk_len = total_seq_len // plan.sp_size
    if chunk_len * plan.sp_size != total_seq_len:
        raise ValueError(f"total_seq_len ({total_seq_len}) must be divisible by sp_size ({plan.sp_size}).")
    parts = [np.arange(r * chunk_len, (r + 1) * chunk_len, dtype=np.int32) for grp in plan.q_groups for r in grp]
    return np.concatenate(parts, axis=0)


def hybrid_q_group_index(plan: HybridUlyssesPlan) -> Array:
    """Return this rank's ``int32`` Q-group index in ``[0, plan.sp_q)``."""
    if plan.sp_q == 1:
        return jnp.asarray(0, dtype=jnp.int32)
    lut = jnp.asarray(plan.rank_to_q_group, dtype=jnp.int32)
    return lut[lax.axis_index(plan.axis_name)]


def hybrid_h_index(plan: HybridUlyssesPlan) -> Array:
    """Return this rank's ``int32`` head-slice index in ``[0, plan.sp_h)``."""
    if plan.sp_h == 1:
        return jnp.asarray(0, dtype=jnp.int32)
    lut = jnp.asarray(plan.rank_to_h_idx, dtype=jnp.int32)
    return lut[lax.axis_index(plan.axis_name)]


def _half_swap_seq(x: Array, axis_name: str, sp_size: int, seq_axis: int) -> Array:
    """Self-inverse zigzag swap of the second half of ``seq_axis`` across ``r <-> sp-1-r``."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    half = x.shape[s_ax] // 2
    first = lax.slice_in_dim(x, 0, half, axis=s_ax)
    second = lax.slice_in_dim(x, half, 2 * half, axis=s_ax)
    perm = [(i, sp_size - 1 - i) for i in range(sp_size)]
    swapped = lax.ppermute(second, axis_name, perm=perm)
    return jnp.concatenate([first, swapped], axis=s_ax)


def hybrid_q_to_sub(
    x: Array,
    plan: HybridUlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
) -> Array:
    """Transform sequence-sharded Q to hybrid Ulysses x zigzag Q-shard layout."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    if plan.sp_q == 1:
        return lax.all_to_all(x, plan.axis_name, split_axis=h_ax, concat_axis=s_ax, tiled=True)
    if plan.use_half_swap:
        return _half_swap_seq(x, plan.axis_name, plan.sp_size, s_ax)
    if plan.sp_h == 1:
        return x
    return lax.all_to_all(
        x,
        plan.axis_name,
        split_axis=h_ax,
        concat_axis=s_ax,
        axis_index_groups=plan.q_groups,
        tiled=True,
    )


def hybrid_out_to_sharded(
    x: Array,
    plan: HybridUlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
) -> Array:
    """Inverse of :func:`hybrid_q_to_sub`: restore standard sequence-sharded output layout."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    if plan.sp_q == 1:
        return lax.all_to_all(x, plan.axis_name, split_axis=s_ax, concat_axis=h_ax, tiled=True)
    if plan.use_half_swap:
        return _half_swap_seq(x, plan.axis_name, plan.sp_size, s_ax)
    if plan.sp_h == 1:
        return x
    return lax.all_to_all(
        x,
        plan.axis_name,
        split_axis=s_ax,
        concat_axis=h_ax,
        axis_index_groups=plan.q_groups,
        tiled=True,
    )


def hybrid_q_metadata_to_sub(
    x: Array | None,
    plan: HybridUlyssesPlan,
    *,
    seq_axis: int = 1,
    is_sharded: bool = True,
) -> Array | None:
    """Align query segment/position metadata to match :func:`hybrid_q_to_sub` token order."""
    if x is None:
        return None
    s_ax = _normalize_axis(seq_axis, x.ndim)
    if is_sharded:
        if plan.sp_q == 1:
            return lax.all_gather(x, plan.axis_name, axis=s_ax, tiled=True)
        if plan.use_half_swap:
            return _half_swap_seq(x, plan.axis_name, plan.sp_size, s_ax)
        if plan.sp_h == 1:
            return x
        return lax.all_gather(
            x,
            plan.axis_name,
            axis=s_ax,
            axis_index_groups=plan.q_groups,
            tiled=True,
        )
    if plan.sp_q == 1:
        return x
    total_seq = int(x.shape[s_ax])
    q_seqs = build_hybrid_q_sequences(total_seq, plan).reshape(plan.sp_q, total_seq // plan.sp_q)
    idx = jnp.asarray(q_seqs, dtype=jnp.int32)[hybrid_q_group_index(plan)]
    return jnp.take(x, idx, axis=s_ax)


def _hybrid_slice_heads(x: Array, plan: HybridUlyssesPlan, head_axis: int) -> Array:
    """Slice ``x`` along ``head_axis`` for this rank's ``h_idx`` under ``plan``."""
    h_ax = _normalize_axis(head_axis, x.ndim)
    if plan.sp_h == 1:
        return x
    h_sub = x.shape[h_ax] // plan.sp_h
    h_idx = hybrid_h_index(plan)
    return lax.dynamic_slice_in_dim(x, h_idx * h_sub, h_sub, axis=h_ax)


def _hybrid_kv_single_to_full_seq(
    x: Array,
    plan: HybridUlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
    is_seq_sharded: bool = True,
) -> Array:
    """Transform one KV tensor to full natural sequence order ``[0..T-1]`` for ``plan``."""
    s_ax = _normalize_axis(seq_axis, x.ndim)
    h_ax = _normalize_axis(head_axis, x.ndim)
    if not is_seq_sharded:
        if plan.secondary_mode == "all_gather":
            return x
        x_in = jnp.repeat(x, plan.secondary_repeat, axis=h_ax) if plan.secondary_mode == "repeat_all_to_all" else x
        return _hybrid_slice_heads(x_in, plan, h_ax)

    if plan.secondary_mode == "all_gather":
        return lax.all_gather(x, plan.axis_name, axis=s_ax, tiled=True)

    x_in = jnp.repeat(x, plan.secondary_repeat, axis=h_ax) if plan.secondary_mode == "repeat_all_to_all" else x
    if plan.sp_q == 1:
        return lax.all_to_all(x_in, plan.axis_name, split_axis=h_ax, concat_axis=s_ax, tiled=True)

    # Hybrid sp_h > 1, sp_q > 1, Hkv > 1:
    # 1) all_to_all within q_groups splits KV heads sp_h-way and gathers sp_h chunks.
    # 2) all_gather within h_groups gathers remaining sp_q groups for the same KV head slice.
    # 3) static chunk unpermute restores natural [0..sp-1] sequence order.
    chunk_len = int(x_in.shape[s_ax])
    x_q = lax.all_to_all(
        x_in,
        plan.axis_name,
        split_axis=h_ax,
        concat_axis=s_ax,
        axis_index_groups=plan.q_groups,
        tiled=True,
    )
    x_full_perm = lax.all_gather(
        x_q,
        plan.axis_name,
        axis=s_ax,
        axis_index_groups=plan.h_groups,
        tiled=True,
    )
    chunk_order = [r for grp in plan.q_groups for r in grp]
    if chunk_order == list(range(plan.sp_size)):
        return x_full_perm
    pos_of = {r: pos for pos, r in enumerate(chunk_order)}
    parts = [
        lax.slice_in_dim(x_full_perm, pos_of[r] * chunk_len, (pos_of[r] + 1) * chunk_len, axis=s_ax)
        for r in range(plan.sp_size)
    ]
    return jnp.concatenate(parts, axis=s_ax)


def hybrid_kv_to_full_seq(
    tensors: tuple[Array, ...],
    plan: HybridUlyssesPlan,
    *,
    seq_axis: int,
    head_axis: int,
    is_seq_sharded: tuple[bool, ...] | bool = True,
) -> tuple[Array, ...]:
    """Fused multi-tensor KV transfer to full natural sequence order for ``plan``."""
    if not tensors:
        return ()
    sharded_flags = (is_seq_sharded,) * len(tensors) if isinstance(is_seq_sharded, bool) else tuple(is_seq_sharded)
    if len(tensors) > 1 and all(sharded_flags) and len({(t.shape, t.dtype) for t in tensors}) == 1:
        packed = jnp.stack(tensors, axis=0)
        packed_full = _hybrid_kv_single_to_full_seq(
            packed,
            plan,
            seq_axis=_normalize_axis(seq_axis, tensors[0].ndim) + 1,
            head_axis=_normalize_axis(head_axis, tensors[0].ndim) + 1,
            is_seq_sharded=True,
        )
        return tuple(packed_full[i] for i in range(len(tensors)))

    return tuple(
        _hybrid_kv_single_to_full_seq(t, plan, seq_axis=seq_axis, head_axis=head_axis, is_seq_sharded=flag)
        for t, flag in zip(tensors, sharded_flags, strict=True)
    )


def hybrid_slice_softmax_aux(
    softmax_aux: Array | None,
    plan: HybridUlyssesPlan,
    *,
    allow_1d_kv_head: bool = False,
    treat_1d_as_shared: bool = False,
) -> Array | None:
    """Align ``softmax_aux`` (attention sinks) to this rank's hybrid head slice."""
    if softmax_aux is None:
        return None
    if softmax_aux.ndim == 1:
        length = int(softmax_aux.shape[0])
        if treat_1d_as_shared:
            return jnp.broadcast_to(softmax_aux[None, :], (plan.primary_heads_sub, length))
        if length == plan.primary_heads_local:
            return _hybrid_slice_heads(softmax_aux, plan, head_axis=0)
        if allow_1d_kv_head and length == plan.secondary_heads_local:
            reps = plan.primary_heads_local // plan.secondary_heads_local
            expanded = jnp.repeat(softmax_aux, reps, axis=0)[:, None]
            return _hybrid_slice_heads(expanded, plan, head_axis=0)
        return jnp.broadcast_to(softmax_aux[None, :], (plan.primary_heads_sub, length))
    if softmax_aux.ndim == 2:
        rows = int(softmax_aux.shape[0])
        if rows == 1:
            return jnp.broadcast_to(softmax_aux, (plan.primary_heads_sub, softmax_aux.shape[1]))
        if rows == plan.primary_heads_local:
            return _hybrid_slice_heads(softmax_aux, plan, head_axis=0)
        if rows == plan.secondary_heads_local:
            reps = plan.primary_heads_local // plan.secondary_heads_local
            expanded = jnp.repeat(softmax_aux, reps, axis=0)
            return _hybrid_slice_heads(expanded, plan, head_axis=0)
        raise ValueError(
            f"softmax_aux first dim ({rows}) must be 1, local_q_heads ({plan.primary_heads_local}), "
            f"or local_kv_heads ({plan.secondary_heads_local})."
        )
    raise ValueError(f"softmax_aux must be 1D or 2D, got shape {softmax_aux.shape}.")


def gather_sequence_metadata(
    x: Array | None,
    axis_name: str,
    *,
    seq_axis: int = 1,
    is_sharded: bool = True,
) -> Array | None:
    """Gather a sequence-sharded metadata array (e.g. segment or position IDs) to full length."""
    if x is None or not is_sharded:
        return x
    s_ax = _normalize_axis(seq_axis, x.ndim)
    return lax.all_gather(x, axis_name, axis=s_ax, tiled=True)


def ulysses_4d_pairwise_to_full_seq(
    x: Array | None,
    spec: PartitionSpec | None,
    axis_name: str,
    *,
    sp_size: int,
    local_q_heads: int,
) -> Array | None:
    """Align a 4-D ``[batch, 1|num_heads, q_len, kv_len]`` bias or mask for Ulysses SP."""
    if x is None:
        return None
    if x.ndim == 2:
        return gather_sequence_metadata(x, axis_name, seq_axis=1, is_sharded=spec_uses_axis(spec, 1, axis_name))
    if x.ndim == 3:
        out = gather_sequence_metadata(x, axis_name, seq_axis=2, is_sharded=spec_uses_axis(spec, 2, axis_name))
        return gather_sequence_metadata(out, axis_name, seq_axis=1, is_sharded=spec_uses_axis(spec, 1, axis_name))
    if x.ndim != 4:
        raise ValueError(f"Expected 2D/3D/4D bias or mask tensor, got rank {x.ndim} with shape {x.shape}.")

    out = x
    if spec_uses_axis(spec, 3, axis_name):
        out = lax.all_gather(out, axis_name, axis=3, tiled=True)

    q_sharded = spec_uses_axis(spec, 2, axis_name)
    if out.shape[1] == 1:
        if q_sharded:
            out = lax.all_gather(out, axis_name, axis=2, tiled=True)
        return out
    if out.shape[1] == local_q_heads:
        if q_sharded:
            return ulysses_to_full_seq(out, axis_name, seq_axis=2, head_axis=1)
        return slice_heads_for_rank(out, axis_name, head_axis=1, sp_size=sp_size)
    raise ValueError(
        f"4-D bias/mask head dimension ({out.shape[1]}) must be 1 or local query heads ({local_q_heads}) "
        "under Ulysses sequence parallelism."
    )


def slice_head_param_for_rank(
    x: Array | None,
    axis_name: str,
    *,
    head_axis: int,
    sp_size: int,
    local_heads: int,
) -> Array | None:
    """Slice an optional per-head parameter (e.g. ``g_gamma``) along ``head_axis`` for this rank."""
    if x is None:
        return None
    h_ax = _normalize_axis(head_axis, x.ndim)
    dim = int(x.shape[h_ax])
    if dim == 1:
        return x
    if dim == local_heads:
        return slice_heads_for_rank(x, axis_name, head_axis=h_ax, sp_size=sp_size)
    raise ValueError(f"Per-head parameter dimension {dim} at axis {h_ax} does not match 1 or local_heads={local_heads}.")


def slice_softmax_aux_for_rank(
    softmax_aux: Array | None,
    plan: UlyssesPlan,
    *,
    allow_1d_kv_head: bool = False,
    treat_1d_as_shared: bool = False,
) -> Array | None:
    """Align ``softmax_aux`` (attention sinks) to this rank's Ulysses head slice.

    Handles 1-D per-query-head, 1-D shared (broadcast to 2-D
    ``(primary_heads_sub, S)`` so a shared sink vector whose length happens to
    equal ``primary_heads_sub`` is never misclassified as per-head inside the
    kernel), and 2-D ``(1, S)``, ``(Hq, S)``, and ``(Hkv, S)`` layouts.

    When ``treat_1d_as_shared=True`` (used by ``ring_attention``, where every
    1-D ``softmax_aux`` is shared across all heads), a 1-D tensor ``(S,)`` is
    always broadcast to ``(primary_heads_sub, S)`` even if
    ``S == plan.primary_heads_local``.
    """
    if softmax_aux is None:
        return None
    if softmax_aux.ndim == 1:
        length = int(softmax_aux.shape[0])
        if treat_1d_as_shared:
            return jnp.broadcast_to(softmax_aux[None, :], (plan.primary_heads_sub, length))
        if length == plan.primary_heads_local:
            return slice_heads_for_rank(softmax_aux, plan.axis_name, head_axis=0, sp_size=plan.sp_size)
        if allow_1d_kv_head and length == plan.secondary_heads_local:
            reps = plan.primary_heads_local // plan.secondary_heads_local
            expanded = jnp.repeat(softmax_aux, reps, axis=0)[:, None]
            return slice_heads_for_rank(expanded, plan.axis_name, head_axis=0, sp_size=plan.sp_size)
        # Shared sinks: broadcast to (primary_heads_sub, S) so every backend
        # (including XLA blocksparse, which rejects (1, S) when H_kv > 1) treats
        # them unambiguously as shared across all heads on this rank.
        return jnp.broadcast_to(softmax_aux[None, :], (plan.primary_heads_sub, length))
    if softmax_aux.ndim == 2:
        rows = int(softmax_aux.shape[0])
        if rows == 1:
            return jnp.broadcast_to(softmax_aux, (plan.primary_heads_sub, softmax_aux.shape[1]))
        if rows == plan.primary_heads_local:
            return slice_heads_for_rank(softmax_aux, plan.axis_name, head_axis=0, sp_size=plan.sp_size)
        if rows == plan.secondary_heads_local:
            reps = plan.primary_heads_local // plan.secondary_heads_local
            expanded = jnp.repeat(softmax_aux, reps, axis=0)
            return slice_heads_for_rank(expanded, plan.axis_name, head_axis=0, sp_size=plan.sp_size)
        raise ValueError(
            f"softmax_aux first dim ({rows}) must be 1, local_q_heads ({plan.primary_heads_local}), "
            f"or local_kv_heads ({plan.secondary_heads_local})."
        )
    raise ValueError(f"softmax_aux must be 1D or 2D, got shape {softmax_aux.shape}.")


def global_head_offset(
    mesh: Mesh,
    head_spec_part: object,
    local_heads: int,
    *,
    sp_axis_name: str | None = None,
    sp_sub_heads: int | None = None,
) -> Array:
    """Return the 0-based global starting head index for the current shard.

    Combines any mesh axes sharding the head dimension (e.g. ``tp``) with the
    optional Ulysses sub-head offset along ``sp_axis_name``.
    """
    mesh_shape = dict(getattr(mesh, "shape", {}))
    if head_spec_part is None:
        head_axes: tuple[str, ...] = ()
    elif isinstance(head_spec_part, tuple):
        head_axes = tuple(a for a in head_spec_part if a is not None)
    else:
        head_axes = (str(head_spec_part),)

    shard_idx = jnp.asarray(0, dtype=jnp.int32)
    for ax in head_axes:
        ax_size = int(mesh_shape.get(ax, 1))
        if ax_size > 1:
            shard_idx = shard_idx * ax_size + lax.axis_index(ax).astype(jnp.int32)

    offset = shard_idx * int(local_heads)
    if sp_axis_name is not None and sp_sub_heads is not None:
        offset = offset + lax.axis_index(sp_axis_name).astype(jnp.int32) * int(sp_sub_heads)
    return offset


__all__ = (
    "HybridUlyssesPlan",
    "SecondaryMode",
    "UlyssesPlan",
    "active_sharded_axes",
    "axis_part_uses",
    "build_hybrid_q_sequences",
    "gather_heads_across_sp",
    "gather_sequence_metadata",
    "global_head_offset",
    "hybrid_chunk_len_divisor",
    "hybrid_h_index",
    "hybrid_kv_to_full_seq",
    "hybrid_out_to_sharded",
    "hybrid_q_group_index",
    "hybrid_q_metadata_to_sub",
    "hybrid_q_to_sub",
    "hybrid_slice_softmax_aux",
    "is_sequence_sharded",
    "local_head_count",
    "mesh_axis_size",
    "plan_hybrid_ulysses_heads",
    "plan_ulysses_heads",
    "resolve_pallas_hybrid_plan",
    "slice_head_param_for_rank",
    "slice_heads_for_rank",
    "slice_softmax_aux_for_rank",
    "spec_axis_names",
    "spec_axis_shard_factor",
    "spec_uses_axis",
    "ulysses_4d_pairwise_to_full_seq",
    "ulysses_secondary_to_full_seq",
    "ulysses_secondary_tuple_to_full_seq",
    "ulysses_to_full_seq",
    "ulysses_to_sharded_seq",
    "validate_sequence_sharding",
)
