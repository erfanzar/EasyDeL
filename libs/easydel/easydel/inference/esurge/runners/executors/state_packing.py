# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Leaf packing for compiled-call dispatch cost.

The SPMD hot path passes the model state as a flat tuple of leaves; every
compiled-call dispatch pays a fixed per-leaf host cost (~3.3us/leaf on TPU),
which for a 48-layer model (~700 leaves) is ~2.3ms per decode step - the
dominant host cost of the step.

:class:`StatePacker` reduces the leaf count by stacking groups of identical
leaves (same shape, dtype and sharding - e.g. one tensor kind across the 48
layers) into single ``[group, ...]`` device buffers.  Grouping is purely
structural, so every model family works unchanged: hybrid stacks per layer
type, quantized (codes, scales) pairs form their own groups, VLM towers
group among themselves, and any leaf without an identical sibling passes
through unpacked.

Packed copies coexist with the original state (the model and runner keep
their references), so packing is budgeted: groups are selected greedily by
leaves-eliminated-per-byte under ``max_packed_bytes``, which packs the many
small per-layer tensors (norms, projections, biases) and skips huge groups
(stacked MoE expert tables) whose dispatch share is small anyway.

Unpacking happens INSIDE the compiled function (static slices of an
invariant input - views, no copies), so consumers see the original leaf
tuple order exactly.
"""

from __future__ import annotations

import dataclasses
import math
import typing as tp

import jax
import numpy as np
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding

_DEFAULT_MAX_PACKED_BYTES = int(1.5 * 1024**3)
"""Per-device budget for the extra device memory packed copies may occupy."""

_MIN_GROUP_LEAVES = 4
"""Default minimum group size for identical-shape stacking."""

_SLAB_ALIGN_BYTES = 256
"""Per-leaf byte alignment inside 1D flat slabs (satisfies XLA/cuBLAS/TMA alignment)."""


def _align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment``."""
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _is_replicated_sharding(sharding: tp.Any) -> bool:
    """Return whether ``sharding`` places the full tensor on every addressable device."""
    if isinstance(sharding, SingleDeviceSharding):
        return True
    if isinstance(sharding, NamedSharding):
        if bool(getattr(sharding, "is_fully_replicated", False)):
            return True
        mesh = getattr(sharding, "mesh", None)
        if mesh is not None and int(getattr(mesh, "size", 0) or 0) == 1:
            return True
    return False


def _canonical_replicated_sharding(sharding: jax.sharding.Sharding) -> tuple[tuple, jax.sharding.Sharding]:
    """Return ``(group_key, target_1d_sharding)`` for a replicated or single-device leaf."""
    if isinstance(sharding, SingleDeviceSharding):
        return ("single", sharding), sharding
    assert isinstance(sharding, NamedSharding)
    target = NamedSharding(sharding.mesh, PartitionSpec(), memory_kind=sharding.memory_kind)
    return ("named_repl", sharding.memory_kind, sharding.mesh), target


def _canonical_named_spec(spec: PartitionSpec, ndim: int) -> tuple[tp.Any, ...]:
    """Normalize a ``PartitionSpec`` to length ``ndim`` by padding trailing ``None`` axes."""
    raw = tuple(spec)
    if len(raw) >= ndim:
        return raw[:ndim]
    return raw + (None,) * (ndim - len(raw))


def _mesh_axis_size(mesh: tp.Any, axis_spec: tp.Any) -> int:
    """Return the product of mesh axis sizes referenced by ``axis_spec``."""
    if axis_spec is None or mesh is None:
        return 1
    mesh_shape = getattr(mesh, "shape", None)
    if not mesh_shape:
        return 1
    names = axis_spec if isinstance(axis_spec, (tuple, list)) else (axis_spec,)
    prod = 1
    for name in names:
        if isinstance(name, str) and name in mesh_shape:
            prod *= int(mesh_shape[name])
    return prod


def _classify_sharded_slab_spec(
    sharding: NamedSharding,
    shape: tuple[int, ...],
) -> tuple[str, tp.Any, int, int] | None:
    """Classify a single-axis-sharded ``NamedSharding`` eligible for contiguous 2D flat-slab packing.

    Returns ``(kind, axis, shard_factor, trailing_dim)`` where:
        - ``kind == "leading"``: only axis 0 is sharded (``P(axis, None, ...)``) and ``shape[0] % shard_factor == 0``.
          All shapes reshape without communication to ``(shard_factor, local_elems)`` and concatenate along axis 1.
        - ``kind == "trailing"``: only the last axis is sharded (``P(None, ..., axis)``), ``len(shape) >= 2``, and
          ``shape[-1] % shard_factor == 0``. Leaves sharing ``trailing_dim = shape[-1]`` reshape to
          ``(rows, trailing_dim)`` and concatenate along axis 0 without transposes or communication.
    """
    if not shape:
        return None
    mesh = getattr(sharding, "mesh", None)
    if mesh is None:
        return None
    canon = _canonical_named_spec(sharding.spec, len(shape))
    sharded_dims = [dim for dim, axis in enumerate(canon) if axis is not None and _mesh_axis_size(mesh, axis) > 1]
    if len(sharded_dims) != 1:
        return None
    dim = sharded_dims[0]
    axis = canon[dim]
    shard_factor = _mesh_axis_size(mesh, axis)
    if shard_factor <= 1:
        return None
    if dim == 0:
        if shape[0] % shard_factor != 0:
            return None
        return ("leading", axis, shard_factor, 0)
    if dim == len(shape) - 1 and len(shape) >= 2:
        if shape[-1] % shard_factor != 0:
            return None
        return ("trailing", axis, shard_factor, int(shape[-1]))
    return None


def _is_packable_flat_dtype(dtype: tp.Any) -> bool:
    """Return whether ``dtype`` is a standard numeric/bool dtype safe for 1D aligned flat slabs."""
    try:
        dt = jnp.dtype(dtype)
        if jax.dtypes.issubdtype(dt, jax.dtypes.extended):
            return False
        if not (jnp.issubdtype(dt, jnp.number) or dt == jnp.bool_):
            return False
        return int(dt.itemsize) >= 1 and int(jax.dtypes.itemsize_bits(dt)) == int(dt.itemsize) * 8
    except Exception:
        return False


def _leaf_device_bytes(leaf: jax.Array, shape: tuple[int, ...], dtype: tp.Any) -> int:
    """Return the per-device byte footprint of ``leaf`` (accounting for sharding)."""
    try:
        itemsize = int(jnp.dtype(dtype).itemsize)
    except Exception:
        itemsize = int(getattr(getattr(leaf, "dtype", None), "itemsize", 4) or 4)
    sharding = getattr(leaf, "sharding", None)
    if isinstance(sharding, NamedSharding):
        try:
            shard_shape = sharding.shard_shape(shape)
            return int(np.prod(shard_shape, dtype=np.int64)) * itemsize
        except Exception:
            pass
    return int(np.prod(shape, dtype=np.int64)) * itemsize


@dataclasses.dataclass(frozen=True)
class _Group:
    """One packable class of identical leaves.

    Attributes:
        leaf_indices: Positions (in the original leaf tuple) stacked into
            this group, in stacking order.
        shape: Common per-leaf shape.
        dtype: Common leaf dtype (string form).
        sharding: The stacked buffer's sharding (leading axis unsharded).
    """

    leaf_indices: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: str
    sharding: jax.sharding.Sharding


@dataclasses.dataclass(frozen=True)
class _FlatSlabGroup:
    """One 256-byte-aligned 1D flat slab packing heterogeneous replicated leaves.

    Attributes:
        leaf_indices: Positions in the original leaf tuple stored in this slab.
        shapes: Per-leaf original shapes, aligned with ``leaf_indices``.
        offsets: Element offsets in the 1D slab (256-byte aligned).
        sizes: Per-leaf flattened element counts.
        strides: Per-leaf padded element strides (multiples of alignment).
        total_elems: Total 1D slab length in elements.
        dtype: Common leaf dtype (string form).
        sharding: 1D slab sharding (``SingleDeviceSharding`` or replicated ``NamedSharding``).
    """

    leaf_indices: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    total_elems: int
    dtype: str
    sharding: jax.sharding.Sharding


@dataclasses.dataclass(frozen=True)
class _ShardedFlatSlabGroup:
    """One 256-byte-aligned 2D flat slab packing heterogeneous single-axis-sharded leaves.

    Supports two zero-communication, locally contiguous layouts:
        - ``kind == "leading"``: buffer shape ``(shard_factor, total_extent)`` with ``P(axis, None)``.
          Each leaf ``(shard_factor * k, *rest)`` stores its contiguous per-rank chunk in
          ``buf[:, off : off + size].reshape(orig_shape)``.
        - ``kind == "trailing"``: buffer shape ``(total_extent, trailing_dim)`` with ``P(None, axis)``.
          Each leaf ``(*lead, trailing_dim)`` stores its contiguous row range in
          ``buf[off : off + size, :].reshape(orig_shape)``.
    """

    kind: str
    shard_factor: int
    trailing_dim: int
    leaf_indices: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    total_extent: int
    dtype: str
    sharding: jax.sharding.Sharding


class StatePacker:
    """Stack or flat-pack state leaves into grouped buffers for cheap dispatch.

    Built once from a concrete leaf tuple (shapes, dtypes and shardings are
    read from the live arrays); :meth:`pack` then converts any leaf tuple
    with the same structure into the packed argument tuple, and
    :meth:`unpack` (traceable) restores the original order inside a jit.
    """

    def __init__(
        self,
        leaves: tp.Sequence[jax.Array],
        *,
        max_packed_bytes: int = _DEFAULT_MAX_PACKED_BYTES,
        max_leaf_bytes: int | None = None,
        pack_flat_slabs: bool = False,
        min_group_leaves: int | None = None,
        replicated_sharding: jax.sharding.Sharding | None = None,
    ):
        """Plan the packing from a concrete leaf tuple.

        Args:
            leaves: The flat state leaves (concrete, device-resident, carrying
                ``NamedSharding`` or ``SingleDeviceSharding``); the plan keys on
                each leaf's (shape, dtype, sharding-spec).
            max_packed_bytes: Per-device budget for the total bytes of packed
                copies (they coexist with the originals). Groups are chosen
                greedily by leaves-eliminated-per-byte until the budget is
                exhausted.
            max_leaf_bytes: Optional per-device byte cap for an individual leaf
                to be eligible for packing. Leaves larger than this pass
                through unpacked (saving HBM copy overhead and keeping large
                GEMM weights as direct XLA parameters for cuBLAS).
            pack_flat_slabs: When ``True``, heterogeneous-shaped replicated or
                single-device leaves of the same ``(dtype, sharding)`` are
                flattened and concatenated into one 256-byte-aligned 1D slab
                per ``(dtype, sharding)``, and heterogeneous single-axis-sharded
                leaves collapse into zero-communication 2D aligned slabs.
            min_group_leaves: Minimum identical-shape leaves required to form a
                stacked group. Defaults to ``2`` when ``pack_flat_slabs=True``
                and ``4`` otherwise.
            replicated_sharding: Optional target full-mesh replicated sharding
                for 1D flat slabs so ``SingleDeviceSharding`` and replicated
                ``NamedSharding`` leaves pack onto one consistent device set.
        """
        self.num_leaves = len(leaves)
        leaf_cap = None if max_leaf_bytes is None else max(0, int(max_leaf_bytes))
        min_group = (
            max(2, int(min_group_leaves))
            if min_group_leaves is not None
            else (2 if pack_flat_slabs else _MIN_GROUP_LEAVES)
        )
        budget = int(max_packed_bytes)
        groups: list[_Group] = []
        flat_slabs: list[_FlatSlabGroup] = []
        sharded_flat_slabs: list[_ShardedFlatSlabGroup] = []

        if pack_flat_slabs:
            has_multi_device_mesh = any(
                isinstance(getattr(leaf, "sharding", None), NamedSharding)
                and int(getattr(getattr(leaf.sharding, "mesh", None), "size", 1) or 1) > 1
                for leaf in leaves
            )
            # Partition eligible leaves into:
            # 1) replicated / single-device -> 1D 256-byte-aligned flat slabs by (dtype, sharding)
            # 2) single-axis-sharded with heterogeneous shapes -> 2D contiguous zero-comm flat slabs
            # 3) remaining sharded leaves -> identical-shape stacked groups
            repl_buckets: dict[
                tuple, tuple[str, jax.sharding.Sharding, list[tuple[int, int, int, tuple[int, ...]]]]
            ] = {}
            sharded_slab_raw: dict[tuple, list[tuple[int, tuple[int, ...], jax.Array]]] = {}
            sharded_by_key: dict[tuple, list[int]] = {}
            for idx, leaf in enumerate(leaves):
                sharding = getattr(leaf, "sharding", None)
                if not isinstance(sharding, (NamedSharding, SingleDeviceSharding)):
                    continue
                shape = tuple(int(d) for d in leaf.shape)
                dtype = str(leaf.dtype)
                leaf_bytes = _leaf_device_bytes(leaf, shape, leaf.dtype)
                if leaf_cap is not None and leaf_bytes > leaf_cap:
                    continue
                if _is_replicated_sharding(sharding) and _is_packable_flat_dtype(leaf.dtype):
                    if (
                        isinstance(sharding, SingleDeviceSharding)
                        and replicated_sharding is not None
                        and not getattr(replicated_sharding, "is_fully_addressable", True)
                    ):
                        # Multi-host NamedSharding is not fully addressable; jax.device_put
                        # cannot directly promote a SingleDeviceSharding Array onto it.
                        continue
                    if replicated_sharding is not None:
                        sh_key: tuple = ("target_repl", replicated_sharding)
                        target_sharding = replicated_sharding
                    elif has_multi_device_mesh and isinstance(sharding, SingleDeviceSharding):
                        # Avoid creating a 1-device slab alongside multi-device mesh arguments
                        # when the caller did not specify a full-mesh replicated target.
                        continue
                    else:
                        sh_key, target_sharding = _canonical_replicated_sharding(sharding)
                    bucket_key = (dtype, sh_key)
                    entry = repl_buckets.get(bucket_key)
                    numel = int(np.prod(shape, dtype=np.int64))
                    itemsize = int(jnp.dtype(leaf.dtype).itemsize)
                    align_elems = max(1, _SLAB_ALIGN_BYTES // max(1, itemsize))
                    stride = _align_up(numel, align_elems)
                    stride_bytes = stride * itemsize
                    if entry is None:
                        repl_buckets[bucket_key] = (dtype, target_sharding, [(stride_bytes, idx, numel, shape)])
                    else:
                        entry[2].append((stride_bytes, idx, numel, shape))
                elif isinstance(sharding, NamedSharding):
                    cls_info = (
                        _classify_sharded_slab_spec(sharding, shape) if _is_packable_flat_dtype(leaf.dtype) else None
                    )
                    if cls_info is not None:
                        kind, axis, shard_factor, trailing_dim = cls_info
                        slab_key = (kind, dtype, axis, shard_factor, trailing_dim, sharding.memory_kind, sharding.mesh)
                        sharded_slab_raw.setdefault(slab_key, []).append((idx, shape, leaf))
                    else:
                        canon_spec = _canonical_named_spec(sharding.spec, len(shape))
                        key = ("named", shape, dtype, canon_spec, sharding.memory_kind, sharding.mesh)
                        sharded_by_key.setdefault(key, []).append(idx)

            # Route each single-axis-sharded bucket:
            # - Homogeneous shape (all leaves share one shape) -> stacked _Group (zero alignment padding waste).
            # - Heterogeneous shapes (>=2 distinct shapes) -> 2D _ShardedFlatSlabGroup (collapses all shapes into 1 buffer).
            sharded_slab_buckets: dict[
                tuple,
                tuple[str, str, int, int, jax.sharding.Sharding, list[tuple[int, int, int, int, tuple[int, ...]]]],
            ] = {}
            for slab_key, raw_entries in sharded_slab_raw.items():
                kind, dtype, axis, shard_factor, trailing_dim, memory_kind, mesh = slab_key
                distinct_shapes = {shape for _, shape, _ in raw_entries}
                if len(distinct_shapes) <= 1:
                    for idx, shape, leaf in raw_entries:
                        leaf_sh = leaf.sharding
                        assert isinstance(leaf_sh, NamedSharding)
                        canon_spec = _canonical_named_spec(leaf_sh.spec, len(shape))
                        key = ("named", shape, dtype, canon_spec, memory_kind, mesh)
                        sharded_by_key.setdefault(key, []).append(idx)
                    continue
                itemsize = int(jnp.dtype(dtype).itemsize)
                if kind == "leading":
                    target_sharding = NamedSharding(mesh, PartitionSpec(axis, None), memory_kind=memory_kind)
                    align_elems = max(1, _SLAB_ALIGN_BYTES // max(1, itemsize))
                    items: list[tuple[int, int, int, int, tuple[int, ...]]] = []
                    for idx, shape, _leaf in raw_entries:
                        local_elems = int(np.prod(shape, dtype=np.int64)) // shard_factor
                        stride = _align_up(local_elems, align_elems)
                        stride_bytes = stride * itemsize
                        items.append((stride_bytes, idx, local_elems, stride, shape))
                else:
                    target_sharding = NamedSharding(mesh, PartitionSpec(None, axis), memory_kind=memory_kind)
                    local_cols = trailing_dim // shard_factor
                    row_bytes = max(1, local_cols * itemsize)
                    align_rows = _SLAB_ALIGN_BYTES // math.gcd(_SLAB_ALIGN_BYTES, row_bytes)
                    items = []
                    for idx, shape, _leaf in raw_entries:
                        rows = int(np.prod(shape[:-1], dtype=np.int64))
                        stride_rows = _align_up(rows, align_rows)
                        stride_bytes = stride_rows * row_bytes
                        items.append((stride_bytes, idx, rows, stride_rows, shape))
                sharded_slab_buckets[slab_key] = (kind, dtype, shard_factor, trailing_dim, target_sharding, items)

            # Build unified greedy candidate pool across stacked sharded groups and all flat-slab items
            # (replicated 1D slabs + sharded 2D slabs), racing by leaves-eliminated-per-byte.
            sharded_candidates: list[tuple[float, int, tuple, list[int]]] = []
            for key, idxs in sharded_by_key.items():
                if len(idxs) < min_group:
                    continue
                shape, dtype = key[1], key[2]
                leaf_bytes = _leaf_device_bytes(leaves[idxs[0]], shape, leaves[idxs[0]].dtype)
                group_bytes = leaf_bytes * len(idxs)
                saved = len(idxs) - 1
                sharded_candidates.append((saved / max(group_bytes, 1), group_bytes, key, idxs))

            # Unified slab items: (density, stride_bytes, is_sharded, bucket_key, idx, size, stride, shape)
            slab_items: list[tuple[float, int, bool, tuple, int, int, int, tuple[int, ...]]] = []
            for bucket_key, (dtype, _target_sharding, items) in repl_buckets.items():
                if len(items) < 2:
                    continue
                itemsize = max(1, int(jnp.dtype(dtype).itemsize))
                for stride_bytes, idx, numel, shape in items:
                    slab_items.append(
                        (
                            1.0 / max(stride_bytes, 1),
                            stride_bytes,
                            False,
                            bucket_key,
                            idx,
                            numel,
                            stride_bytes // itemsize,
                            shape,
                        )
                    )
            for slab_key, (_kind, _dtype, _sf, _td, _target_sharding, items) in sharded_slab_buckets.items():
                if len(items) < 2:
                    continue
                for stride_bytes, idx, size, stride, shape in items:
                    slab_items.append(
                        (1.0 / max(stride_bytes, 1), stride_bytes, True, slab_key, idx, size, stride, shape)
                    )

            # Merge-select greedily by density (leaves saved per byte) so tiny leaves always pack first.
            # Defer deducting the 1st leaf of any slab bucket until a 2nd leaf from the same bucket fits,
            # so singleton buckets never consume budget or strand other buckets.
            chosen_repl: dict[tuple, list[tuple[int, int, int, int, tuple[int, ...]]]] = {}
            chosen_sharded_slab: dict[tuple, list[tuple[int, int, int, int, tuple[int, ...]]]] = {}
            pending_first: dict[tuple[bool, tuple], tuple[int, int, int, int, tuple[int, ...]]] = {}
            sharded_candidates.sort(key=lambda c: (-c[0], c[1]))
            slab_items.sort(key=lambda c: (-c[0], c[1], c[4]))

            si, ri = 0, 0
            while si < len(sharded_candidates) or ri < len(slab_items):
                take_sharded = False
                if si < len(sharded_candidates) and ri < len(slab_items):
                    take_sharded = sharded_candidates[si][0] >= slab_items[ri][0]
                elif si < len(sharded_candidates):
                    take_sharded = True

                if take_sharded:
                    _, group_bytes, key, idxs = sharded_candidates[si]
                    si += 1
                    if group_bytes > budget:
                        continue
                    budget -= group_bytes
                    shape, dtype = key[1], key[2]
                    leaf_sharding = leaves[idxs[0]].sharding
                    assert isinstance(leaf_sharding, NamedSharding)
                    stacked_sharding: jax.sharding.Sharding = NamedSharding(
                        leaf_sharding.mesh,
                        PartitionSpec(None, *tuple(leaf_sharding.spec)),
                        memory_kind=leaf_sharding.memory_kind,
                    )
                    groups.append(
                        _Group(leaf_indices=tuple(idxs), shape=tuple(shape), dtype=dtype, sharding=stacked_sharding)
                    )
                else:
                    _, stride_bytes, is_sharded, bucket_key, idx, size, stride, shape = slab_items[ri]
                    ri += 1
                    chosen_map = chosen_sharded_slab if is_sharded else chosen_repl
                    item = (stride_bytes, idx, size, stride, shape)
                    if bucket_key in chosen_map:
                        if stride_bytes > budget:
                            continue
                        budget -= stride_bytes
                        chosen_map[bucket_key].append(item)
                    else:
                        pkey = (is_sharded, bucket_key)
                        first = pending_first.get(pkey)
                        if first is None:
                            if stride_bytes <= budget:
                                pending_first[pkey] = item
                        else:
                            pair_bytes = first[0] + stride_bytes
                            if pair_bytes <= budget:
                                budget -= pair_bytes
                                pending_first.pop(pkey, None)
                                chosen_map[bucket_key] = [first, item]

            for bucket_key, picked in chosen_repl.items():
                dtype, target_sharding, _ = repl_buckets[bucket_key]
                picked.sort(key=lambda item: item[1])  # deterministic original-leaf order
                leaf_indices: list[int] = []
                shapes: list[tuple[int, ...]] = []
                offsets: list[int] = []
                sizes: list[int] = []
                strides: list[int] = []
                cursor = 0
                for _stride_bytes, idx, numel, stride, shape in picked:
                    leaf_indices.append(idx)
                    shapes.append(shape)
                    offsets.append(cursor)
                    sizes.append(numel)
                    strides.append(stride)
                    cursor += stride
                flat_slabs.append(
                    _FlatSlabGroup(
                        leaf_indices=tuple(leaf_indices),
                        shapes=tuple(shapes),
                        offsets=tuple(offsets),
                        sizes=tuple(sizes),
                        strides=tuple(strides),
                        total_elems=cursor,
                        dtype=dtype,
                        sharding=target_sharding,
                    )
                )

            for slab_key, picked in chosen_sharded_slab.items():
                kind, dtype, shard_factor, trailing_dim, target_sharding, _ = sharded_slab_buckets[slab_key]
                picked.sort(key=lambda item: item[1])
                leaf_indices = []
                shapes = []
                offsets = []
                sizes = []
                strides = []
                cursor = 0
                for _stride_bytes, idx, size, stride, shape in picked:
                    leaf_indices.append(idx)
                    shapes.append(shape)
                    offsets.append(cursor)
                    sizes.append(size)
                    strides.append(stride)
                    cursor += stride
                sharded_flat_slabs.append(
                    _ShardedFlatSlabGroup(
                        kind=kind,
                        shard_factor=shard_factor,
                        trailing_dim=trailing_dim,
                        leaf_indices=tuple(leaf_indices),
                        shapes=tuple(shapes),
                        offsets=tuple(offsets),
                        sizes=tuple(sizes),
                        strides=tuple(strides),
                        total_extent=cursor,
                        dtype=dtype,
                        sharding=target_sharding,
                    )
                )
        else:
            by_key: dict[tuple, list[int]] = {}
            for idx, leaf in enumerate(leaves):
                sharding = getattr(leaf, "sharding", None)
                if isinstance(sharding, NamedSharding):
                    # ``sharding.mesh`` itself, not ``id(...)``: ``Mesh`` hashes and
                    # compares structurally, so equal-but-distinct mesh objects (parts
                    # of the state placed by different code paths) group together
                    # instead of splitting below ``_MIN_GROUP_LEAVES`` and silently
                    # losing the packing.
                    key = (
                        "named",
                        tuple(leaf.shape),
                        str(leaf.dtype),
                        str(sharding.spec),
                        sharding.memory_kind,
                        sharding.mesh,
                    )
                elif isinstance(sharding, SingleDeviceSharding):
                    key = ("single", tuple(leaf.shape), str(leaf.dtype), sharding)
                else:
                    continue
                by_key.setdefault(key, []).append(idx)

            candidates: list[tuple[float, int, tuple, list[int]]] = []
            for key, idxs in by_key.items():
                if len(idxs) < min_group:
                    continue
                shape, dtype = key[1], key[2]
                leaf_bytes = _leaf_device_bytes(leaves[idxs[0]], shape, leaves[idxs[0]].dtype)
                if leaf_cap is not None and leaf_bytes > leaf_cap:
                    continue
                group_bytes = leaf_bytes * len(idxs)
                saved = len(idxs) - 1
                candidates.append((saved / max(group_bytes, 1), group_bytes, key, idxs))

            candidates.sort(key=lambda c: (-c[0], c[1]))
            for _, group_bytes, key, idxs in candidates:
                if group_bytes > budget:
                    continue
                budget -= group_bytes
                shape, dtype = key[1], key[2]
                leaf_sharding = leaves[idxs[0]].sharding
                if isinstance(leaf_sharding, NamedSharding):
                    stacked_sharding = NamedSharding(
                        leaf_sharding.mesh,
                        PartitionSpec(None, *tuple(leaf_sharding.spec)),
                        memory_kind=leaf_sharding.memory_kind,
                    )
                else:
                    stacked_sharding = leaf_sharding
                groups.append(
                    _Group(leaf_indices=tuple(idxs), shape=tuple(shape), dtype=dtype, sharding=stacked_sharding)
                )

        self.groups = tuple(groups)
        self.flat_slabs = tuple(flat_slabs)
        self.sharded_flat_slabs = tuple(sharded_flat_slabs)
        self._grouped_leaf_set = frozenset(
            [i for g in self.groups for i in g.leaf_indices]
            + [i for s in self.flat_slabs for i in s.leaf_indices]
            + [i for s in self.sharded_flat_slabs for i in s.leaf_indices]
        )
        self.passthrough_indices = tuple(i for i in range(self.num_leaves) if i not in self._grouped_leaf_set)
        self.packed_bytes = int(max_packed_bytes) - budget
        self.packed_arg_count = (
            len(self.groups) + len(self.flat_slabs) + len(self.sharded_flat_slabs) + len(self.passthrough_indices)
        )
        # Per-group compiled stackers emit arrays directly with ``group.sharding`` (NamedSharding),
        # avoiding eager ``jnp.stack`` producing a GSPMDSharding that can trip JAX's
        # ``_different_device_order_reshard`` assertion inside ``jax.device_put`` on multi-host meshes.
        self._group_stack_fns = tuple(
            jax.jit(lambda xs: jnp.stack(xs, axis=0), out_shardings=group.sharding) for group in self.groups
        )
        self._flat_slab_pack_fns = tuple(self._make_flat_slab_packer(slab) for slab in self.flat_slabs)
        self._sharded_flat_slab_pack_fns = tuple(
            self._make_sharded_flat_slab_packer(slab) for slab in self.sharded_flat_slabs
        )

    @staticmethod
    def _make_flat_slab_packer(slab: _FlatSlabGroup) -> tp.Callable[[tp.Sequence[jax.Array]], jax.Array]:
        """Build a compiled 1D aligned concatenator for one :class:`_FlatSlabGroup`."""
        strides = slab.strides
        sizes = slab.sizes

        def _concat_aligned(xs: tp.Sequence[jax.Array]) -> jax.Array:
            parts: list[jax.Array] = []
            for x, size, stride in zip(xs, sizes, strides, strict=True):
                flat = x.reshape((size,))
                pad = stride - size
                if pad > 0:
                    flat = jnp.pad(flat, (0, pad))
                parts.append(flat)
            return jnp.concatenate(parts, axis=0)

        return jax.jit(_concat_aligned, out_shardings=slab.sharding)

    @staticmethod
    def _make_sharded_flat_slab_packer(slab: _ShardedFlatSlabGroup) -> tp.Callable[[tp.Sequence[jax.Array]], jax.Array]:
        """Build a compiled zero-communication 2D aligned concatenator for one :class:`_ShardedFlatSlabGroup`."""
        strides = slab.strides
        sizes = slab.sizes
        if slab.kind == "leading":
            shard_factor = slab.shard_factor

            def _concat_leading(xs: tp.Sequence[jax.Array]) -> jax.Array:
                parts: list[jax.Array] = []
                for x, local_elems, stride in zip(xs, sizes, strides, strict=True):
                    flat2d = x.reshape((shard_factor, local_elems))
                    pad = stride - local_elems
                    if pad > 0:
                        flat2d = jnp.pad(flat2d, ((0, 0), (0, pad)))
                    parts.append(flat2d)
                return jnp.concatenate(parts, axis=1)

            return jax.jit(_concat_leading, out_shardings=slab.sharding)

        trailing_dim = slab.trailing_dim

        def _concat_trailing(xs: tp.Sequence[jax.Array]) -> jax.Array:
            parts: list[jax.Array] = []
            for x, rows, stride_rows in zip(xs, sizes, strides, strict=True):
                mat = x.reshape((rows, trailing_dim))
                pad = stride_rows - rows
                if pad > 0:
                    mat = jnp.pad(mat, ((0, pad), (0, 0)))
                parts.append(mat)
            return jnp.concatenate(parts, axis=0)

        return jax.jit(_concat_trailing, out_shardings=slab.sharding)

    @property
    def num_packed_buffers(self) -> int:
        """Number of executor-owned packed buffers (stacked groups + 1D/2D flat slabs)."""
        return len(self.groups) + len(self.flat_slabs) + len(self.sharded_flat_slabs)

    @property
    def is_effective(self) -> bool:
        """Whether packing meaningfully reduces the argument count."""
        return (
            bool(self.groups or self.flat_slabs or self.sharded_flat_slabs) and self.packed_arg_count < self.num_leaves
        )

    def pack(self, leaves: tp.Sequence[jax.Array]) -> tuple[jax.Array, ...]:
        """Stack/concat grouped leaves into device buffers; pass singles through.

        Runs real device work (one stack/concat per packed buffer) - call at
        load/weight-swap time, never on the hot path.

        Args:
            leaves: Leaf tuple with the same structure the packer was built
                from.

        Returns:
            ``(*stacked_groups, *flat_slabs, *sharded_flat_slabs, *passthrough_leaves)``.
        """
        if len(leaves) != self.num_leaves:
            raise ValueError(f"StatePacker built for {self.num_leaves} leaves, got {len(leaves)}.")
        packed: list[jax.Array] = []
        for group, stack_fn in zip(self.groups, self._group_stack_fns, strict=True):
            packed.append(stack_fn([leaves[i] for i in group.leaf_indices]))
        for slab, pack_fn in zip(self.flat_slabs, self._flat_slab_pack_fns, strict=True):
            target_sharding = slab.sharding
            target_devices = getattr(target_sharding, "device_set", None)
            slab_inputs = [
                jax.device_put(leaves[i], target_sharding)
                if target_devices is not None
                and getattr(getattr(leaves[i], "sharding", None), "device_set", None) != target_devices
                else leaves[i]
                for i in slab.leaf_indices
            ]
            packed.append(pack_fn(slab_inputs))
        for slab, pack_fn in zip(self.sharded_flat_slabs, self._sharded_flat_slab_pack_fns, strict=True):
            packed.append(pack_fn([leaves[i] for i in slab.leaf_indices]))
        for idx in self.passthrough_indices:
            packed.append(leaves[idx])
        return tuple(packed)

    def unpack(self, packed: tp.Sequence[jax.Array]) -> tuple[jax.Array, ...]:
        """Restore the original leaf tuple from packed args (traceable).

        Inside a jit the per-leaf ``group[i]`` and aligned slab slice reads are
        static slices of an invariant input - XLA folds them into consumers.

        Args:
            packed: The tuple produced by :meth:`pack` (or matching tracers).

        Returns:
            Leaves in the original flat order.
        """
        n_groups = len(self.groups)
        n_slabs = len(self.flat_slabs)
        n_sharded_slabs = len(self.sharded_flat_slabs)
        expected = n_groups + n_slabs + n_sharded_slabs + len(self.passthrough_indices)
        if len(packed) != expected:
            raise ValueError(f"StatePacker expected {expected} packed args, got {len(packed)}.")
        leaves: list[jax.Array | None] = [None] * self.num_leaves
        for g_idx, group in enumerate(self.groups):
            stacked = packed[g_idx]
            for slot, leaf_idx in enumerate(group.leaf_indices):
                leaves[leaf_idx] = stacked[slot]
        for s_idx, slab in enumerate(self.flat_slabs):
            buf = packed[n_groups + s_idx]
            for leaf_idx, shape, off, size in zip(slab.leaf_indices, slab.shapes, slab.offsets, slab.sizes, strict=True):
                view = buf[off : off + size]
                leaves[leaf_idx] = view if len(shape) == 1 else view.reshape(shape)
        sharded_base = n_groups + n_slabs
        for ss_idx, slab in enumerate(self.sharded_flat_slabs):
            buf = packed[sharded_base + ss_idx]
            if slab.kind == "leading":
                for leaf_idx, shape, off, local_elems in zip(
                    slab.leaf_indices, slab.shapes, slab.offsets, slab.sizes, strict=True
                ):
                    leaves[leaf_idx] = buf[:, off : off + local_elems].reshape(shape)
            else:
                for leaf_idx, shape, off, rows in zip(
                    slab.leaf_indices, slab.shapes, slab.offsets, slab.sizes, strict=True
                ):
                    view = buf[off : off + rows, :]
                    leaves[leaf_idx] = view if len(shape) == 2 else view.reshape(shape)
        pass_base = sharded_base + n_sharded_slabs
        for p_idx, leaf_idx in enumerate(self.passthrough_indices):
            leaves[leaf_idx] = packed[pass_base + p_idx]
        return tuple(leaves)  # type: ignore[return-value]

    def packed_shardings(self, leaf_shardings: tp.Sequence[tp.Any]) -> tuple[tp.Any, ...]:
        """Map per-leaf shardings onto the packed argument order.

        Args:
            leaf_shardings: Sharding per original leaf (same order/length).

        Returns:
            ``(*group_shardings, *flat_slab_shardings, *sharded_flat_slab_shardings, *passthrough_leaf_shardings)``.
        """
        if len(leaf_shardings) != self.num_leaves:
            raise ValueError(f"StatePacker built for {self.num_leaves} leaves, got {len(leaf_shardings)} shardings.")
        out: list[tp.Any] = [g.sharding for g in self.groups]
        out.extend(s.sharding for s in self.flat_slabs)
        out.extend(s.sharding for s in self.sharded_flat_slabs)
        out.extend(leaf_shardings[i] for i in self.passthrough_indices)
        return tuple(out)


__all__ = ("StatePacker",)
