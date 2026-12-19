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

"""JAX-side runtime splitters and TP sharding helpers for fused projections."""

from __future__ import annotations

import typing as tp

import numpy as np
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import PartitionAxis, with_sharding_constraint

from easydel.infra.sharding import (
    OptionalMesh,
    active_dp_spmd_axis,
    inference_mode_forces_decode,
    mesh_axis_size,
    partition_spec_for_mesh,
    resolve_stage_mesh,
    sanitize_partition_spec_for_shape,
    strip_axis_from_spec,
)

from ._types import Array, EasyDeLBaseConfig


def _partition_axis(config: EasyDeLBaseConfig | None = None) -> PartitionAxis:
    partition_axis = getattr(config, "partition_axis", None) if config is not None else None
    if isinstance(partition_axis, dict):
        return PartitionAxis(**partition_axis)
    return partition_axis if partition_axis is not None else PartitionAxis()


def _mesh(config: EasyDeLBaseConfig | None = None) -> OptionalMesh:
    return getattr(config, "mesh", None) if config is not None else None


def tensor_parallel_axis(config: EasyDeLBaseConfig | None = None) -> str | None:
    """Return the configured tensor-parallel mesh axis name."""
    return _partition_axis(config).tensor_parallel_axis


def tensor_parallel_size(
    config: EasyDeLBaseConfig | None = None,
    *,
    tp_axis: str | None = None,
    arr: Array | None = None,
) -> int:
    """Resolve the active tensor-parallel size for ``config`` / ``arr``."""
    tp_axis = tp_axis if tp_axis is not None else tensor_parallel_axis(config)
    if tp_axis is None:
        return 1
    stage_mesh = resolve_stage_mesh(_mesh(config), arr=arr)
    return int(mesh_axis_size(stage_mesh, tp_axis)) if stage_mesh is not None else 1


def _axis_entry(axis: tp.Any) -> tp.Any:
    return tuple(axis) if isinstance(axis, list) else axis


def _fit_axis_entry(axis: tp.Any, dim: int, mesh: OptionalMesh) -> tp.Any:
    """Keep the largest subset of a compound axis that divides ``dim``."""
    axis = _axis_entry(axis)
    if axis is None:
        return None
    if not isinstance(axis, tuple):
        size = int(mesh_axis_size(mesh, axis))
        return axis if size <= 1 or int(dim) % size == 0 else None
    product = int(mesh_axis_size(mesh, axis))
    if product <= 1 or int(dim) % product == 0:
        return axis
    selected: set[tp.Any] = set()
    running = 1
    for candidate in sorted(axis, key=lambda name: int(mesh_axis_size(mesh, name)), reverse=True):
        size = int(mesh_axis_size(mesh, candidate))
        if size <= 1:
            selected.add(candidate)
        elif int(dim) % (running * size) == 0:
            selected.add(candidate)
            running *= size
    kept = tuple(c for c in axis if c in selected)
    return None if not kept else (kept[0] if len(kept) == 1 else kept)


def _clean_fitted_axis(raw: tp.Any, dim: int, mesh: OptionalMesh, tp_axis: str, dp_axis: str | None) -> tp.Any:
    entry = _axis_entry(raw)
    if dp_axis is not None:
        entry = strip_axis_from_spec(PartitionSpec(entry), dp_axis)[0]
    entry = strip_axis_from_spec(PartitionSpec(entry), tp_axis)[0]
    return _fit_axis_entry(entry, dim, mesh)


def with_tp_last_axis_sharding(
    x: Array,
    config: EasyDeLBaseConfig | None = None,
    *,
    tp_axis: str | None = None,
) -> Array:
    """Constrain ``x`` so its last axis is sharded across the TP mesh axis."""
    tp_axis = tp_axis if tp_axis is not None else tensor_parallel_axis(config)
    if tp_axis is None:
        return x
    stage_mesh = resolve_stage_mesh(_mesh(config), arr=x)
    if stage_mesh is None:
        return x
    tp_size = int(mesh_axis_size(stage_mesh, tp_axis))
    if tp_size <= 1 or x.ndim < 1 or int(x.shape[-1]) % tp_size != 0:
        return x

    dp_axis = active_dp_spmd_axis()
    current_spec = partition_spec_for_mesh(x, stage_mesh)
    if len(current_spec) == x.ndim:
        leading = strip_axis_from_spec(PartitionSpec(*tuple(current_spec[:-1])), tp_axis)
        spec = PartitionSpec(*tuple(leading), tp_axis)
    elif config is not None and x.ndim in (2, 3):
        axis = _partition_axis(config)
        is_decode = inference_mode_forces_decode()
        raw_batch = getattr(axis, "decode_batch_axis", axis.batch_axis) if is_decode else axis.batch_axis
        batch_axis = _clean_fitted_axis(raw_batch, int(x.shape[0]), stage_mesh, tp_axis, dp_axis)
        if x.ndim == 3:
            raw_seq = getattr(axis, "decode_query_sequence_axis", None) if is_decode else axis.sequence_axis
            seq_axis = _clean_fitted_axis(raw_seq, int(x.shape[1]), stage_mesh, tp_axis, dp_axis)
            spec = PartitionSpec(batch_axis, seq_axis, tp_axis)
        else:
            spec = PartitionSpec(batch_axis, tp_axis)
    else:
        spec = PartitionSpec(*([None] * (x.ndim - 1)), tp_axis)
    if dp_axis is not None:
        spec = strip_axis_from_spec(spec, dp_axis)
    spec = sanitize_partition_spec_for_shape(spec, tuple(int(dim) for dim in x.shape), stage_mesh)
    return tp.cast(Array, with_sharding_constraint(x, spec, mesh=stage_mesh))


def normalize_segment_sizes(segment_sizes: tp.Sequence[int]) -> tuple[int, ...]:
    """Coerce a sequence of segment widths into ``tuple[int, ...]``."""
    return tuple(int(size) for size in segment_sizes)


def interleave_segments_last_axis(
    segments: tp.Sequence[Array],
    *,
    tp_size: int | None = None,
    config: EasyDeLBaseConfig | None = None,
) -> Array:
    """Pack logical segment tensors into rank-major TP-interleaved order on the last axis."""
    segments = tuple(segments)
    if not segments:
        raise ValueError("segments must not be empty")
    if tp_size is None:
        tp_size = tensor_parallel_size(config, arr=segments[0])
    if tp_size <= 1 or any(int(seg.shape[-1]) % tp_size != 0 for seg in segments):
        return jnp.concatenate(segments, axis=-1)
    chunks_by_segment = [jnp.split(seg, tp_size, axis=-1) for seg in segments]
    chunks = [seg_chunks[rank_idx] for rank_idx in range(tp_size) for seg_chunks in chunks_by_segment]
    return jnp.concatenate(chunks, axis=-1)


def split_interleaved_segments_last_axis(
    x: Array,
    segment_sizes: tp.Sequence[int],
    *,
    tp_size: int | None = None,
    config: EasyDeLBaseConfig | None = None,
    apply_sharding: bool = True,
) -> tuple[Array, ...] | None:
    """Split ``x`` from TP-interleaved segment order along its last axis, or ``None`` if inapplicable."""
    sizes = normalize_segment_sizes(segment_sizes)
    if tp_size is None:
        tp_size = tensor_parallel_size(config, arr=x)
    if tp_size <= 1 or x.ndim < 1 or not sizes:
        return None
    if any(size <= 0 or size % tp_size != 0 for size in sizes) or int(x.shape[-1]) != sum(sizes):
        return None
    local_sizes = tuple(size // tp_size for size in sizes)
    interleaved = jnp.reshape(x, (*x.shape[:-1], tp_size, sum(local_sizes)))
    local_parts = jnp.split(interleaved, tuple(np.cumsum(local_sizes)[:-1].tolist()), axis=-1)
    outputs = tuple(jnp.reshape(part, (*x.shape[:-1], size)) for part, size in zip(local_parts, sizes, strict=True))
    return tuple(with_tp_last_axis_sharding(part, config) for part in outputs) if apply_sharding else outputs


def split_interleaved_pair_last_axis(
    x: Array,
    *,
    tp_size: int | None = None,
    config: EasyDeLBaseConfig | None = None,
    apply_sharding: bool = True,
) -> tuple[Array, Array]:
    """Split an equal-pair TP-interleaved fused activation into ``(first, second)``."""
    fallback = tuple(jnp.split(x, 2, axis=-1))
    if int(x.shape[-1]) % 2 != 0:
        return tp.cast(tuple[Array, Array], fallback)
    half = int(x.shape[-1]) // 2
    parts = split_interleaved_segments_last_axis(
        x, (half, half), tp_size=tp_size, config=config, apply_sharding=apply_sharding
    )
    return tp.cast(tuple[Array, Array], fallback if parts is None else parts)


def keep_interleaved_segments_last_axis(
    x: Array,
    segment_sizes: tp.Sequence[int],
    keep: tp.Sequence[int],
    *,
    tp_size: int | None = None,
    config: EasyDeLBaseConfig | None = None,
    apply_sharding: bool = True,
) -> Array | None:
    """Return concatenated subset ``keep`` of segments from a TP-interleaved tensor."""
    parts = split_interleaved_segments_last_axis(x, segment_sizes, tp_size=tp_size, config=config, apply_sharding=False)
    if parts is None:
        return None
    kept = jnp.concatenate([parts[int(idx)] for idx in keep], axis=-1)
    return with_tp_last_axis_sharding(kept, config) if apply_sharding else kept


def split_contiguous_segments_last_axis(x: Array, segment_sizes: tp.Sequence[int]) -> tuple[Array, ...]:
    """Plain contiguous split of ``x`` along its last axis by ``segment_sizes``."""
    offsets = np.cumsum(normalize_segment_sizes(segment_sizes))[:-1]
    return tuple((np.split if isinstance(x, np.ndarray) else jnp.split)(x, offsets, axis=-1))
