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
"""Canonical sharding configuration and runtime resolution for EasyDeL.

Provides :class:`AxisPolicy` (immutable semantic axis vocabulary) and
:class:`RuntimeShardingResolver` (lowering helper from semantic/metadata
sharding declarations to concrete JAX ``NamedSharding`` / ``PartitionSpec``).
"""

from __future__ import annotations

import contextvars
import copy
import dataclasses
import typing as tp
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.interpreters import pxla
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from spectrax import PartitionAxis, common_types
from spectrax.common_types import EMPTY, MODE_DECODE, MODE_TRAIN, NOT_GIVEN
from spectrax.core.stage_assignment import (
    PIPELINE_STAGE_METADATA_KEY,
    current_stage_assignment,
    metadata_stage_assignment,
    resolve_stage_rank,
)
from spectrax.runtime.types.mesh import MpMdMesh
from spectrax.sharding import current_axis_rules as spx_current_axis_rules
from spectrax.sharding import logical_axis_rules as spx_logical_axis_rules

MeshLike: tp.TypeAlias = spx.SpxMesh | Mesh | MpMdMesh
OptionalMesh: tp.TypeAlias = MeshLike | None
StageMesh: tp.TypeAlias = Mesh | None
AxisEntry = str | tuple[str, ...] | None
AxisEntries = tuple[AxisEntry, ...]
LogicalAxisRules = Sequence[tuple[str, tp.Any]] | Mapping[str, tp.Any]
StageRankResolver = tp.Callable[[tuple[int, int] | None, int], int | None]

_SHARDING_ADJUSTMENT_COUNTER: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "easydel_sharding_adjustment_counter", default=None
)
_MOE_FSDP_SHARD_EXPERT_WEIGHTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "easydel_moe_fsdp_shard_expert_weights", default=False
)
_ACTIVE_DP_SPMD_AXIS: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "easydel_active_dp_spmd_axis", default=None
)


@contextmanager
def collect_sharding_adjustments() -> Iterator[dict[str, int]]:
    """Collect aggregate count of shape/mesh sharding relaxations made within the block."""
    counter = {"count": 0}
    token = _SHARDING_ADJUSTMENT_COUNTER.set(counter)
    try:
        yield counter
    finally:
        _SHARDING_ADJUSTMENT_COUNTER.reset(token)


def _record_sharding_adjustment(before: tp.Any, after: tp.Any) -> None:
    """Increment the active sharding-adjustment counter when a spec changed."""
    if before != after and (counter := _SHARDING_ADJUSTMENT_COUNTER.get()) is not None:
        counter["count"] += 1


@contextmanager
def moe_expert_param_layout_scope(*, fsdp_shard_expert_weights: bool) -> Iterator[None]:
    """Scope the ambient MoE expert-parameter FSDP-sharding policy during module construction."""
    token = _MOE_FSDP_SHARD_EXPERT_WEIGHTS.set(bool(fsdp_shard_expert_weights))
    try:
        yield
    finally:
        _MOE_FSDP_SHARD_EXPERT_WEIGHTS.reset(token)


def moe_fsdp_shard_expert_weights_enabled() -> bool:
    """Return whether the enclosing init scope requests FSDP-sharded MoE expert weights."""
    return _MOE_FSDP_SHARD_EXPERT_WEIGHTS.get()


def active_dp_spmd_axis() -> str | None:
    """Return the mesh axis name mapped by an enclosing ``dp`` ``spmd_axis_name`` ``vmap``, or ``None``."""
    return _ACTIVE_DP_SPMD_AXIS.get()


@contextmanager
def dp_spmd_vmap_scope(dp_axis: str = "dp") -> Iterator[None]:
    """Scope an enclosing ``jax.vmap(..., spmd_axis_name=dp_axis)`` trace so inner specs omit ``dp_axis``."""
    token = _ACTIVE_DP_SPMD_AXIS.set(str(dp_axis))
    try:
        yield
    finally:
        _ACTIVE_DP_SPMD_AXIS.reset(token)


def _strip_compound_axis_entry(entry: tp.Any, axis_name: str) -> tp.Any:
    if isinstance(entry, tuple):
        kept = tuple(a for a in entry if a != axis_name)
        return kept[0] if len(kept) == 1 else (kept if kept else None)
    return entry


def _strip_axis_entry(entry: tp.Any, axis_name: str) -> tp.Any:
    return None if entry == axis_name else _strip_compound_axis_entry(entry, axis_name)


def _map_spec_entries(spec: tp.Any, fn: tp.Callable[[tp.Any], tp.Any]) -> tp.Any:
    if spec is None:
        return None
    if isinstance(spec, PartitionSpec):
        return PartitionSpec(*(fn(d) for d in spec))
    if isinstance(spec, list):
        return [fn(d) for d in spec]
    if isinstance(spec, tuple):
        return tuple(fn(d) for d in spec)
    return spec


def strip_compound_axis_from_spec(spec: tp.Any, axis_name: str = "dp") -> tp.Any:
    """Remove ``axis_name`` from compound axis tuples in ``spec`` while preserving single-axis entries."""
    return _map_spec_entries(spec, lambda d: _strip_compound_axis_entry(d, axis_name))


def strip_axis_from_spec(spec: tp.Any, axis_name: str = "dp") -> tp.Any:
    """Remove ``axis_name`` from a ``PartitionSpec`` (or tuple/list of axis entries)."""
    return _map_spec_entries(spec, lambda d: _strip_axis_entry(d, axis_name))


CANONICAL_MESH_AXIS_NAMES: tuple[str, ...] = ("pp", "dp", "fsdp", "ep", "tp", "sp")
_SIMPLE_SEMANTIC_AXES: tuple[str, ...] = (
    common_types.DATA_PARALLEL,
    common_types.FULLY_SHARDED_DATA_PARALLEL,
    common_types.TENSOR_PARALLEL,
    common_types.SEQUENCE_PARALLEL,
    common_types.EXPERT_PARALLEL,
    common_types.BATCH,
    common_types.LENGTH,
    common_types.QUERY_LENGTH,
    common_types.KV_LENGTH,
    common_types.HEAD,
    common_types.KV_HEAD,
    common_types.EMBED,
    common_types.MLP_INTERMEDIATE,
    common_types.VOCAB,
    common_types.EXPERT,
    common_types.EXPERT_GATE,
    common_types.HEAD_DIM,
    common_types.KV_HEAD_DIM,
    common_types.BIAS_HEAD_SEQ,
    common_types.BIAS_KV_SEQ,
)


def sharding_matches(value: tp.Any, sharding: tp.Any) -> bool:
    """Return whether ``value`` is already placed with ``sharding`` (strict mesh identity for MPMD)."""
    current = getattr(value, "sharding", None)
    if current is None:
        return False
    if current is sharding:
        return True
    if isinstance(current, NamedSharding) and isinstance(sharding, NamedSharding):
        return (
            current.mesh is sharding.mesh
            and current.spec == sharding.spec
            and getattr(current, "memory_kind", None) == getattr(sharding, "memory_kind", None)
        )
    return current == sharding


def device_put_if_sharding_mismatch(value: tp.Any, sharding: tp.Any, *, donate: bool = False) -> tp.Any:
    """Place ``value`` via ``jax.device_put`` only when its current sharding differs from ``sharding``."""
    if sharding is None or not hasattr(value, "shape") or sharding_matches(value, sharding):
        return value
    if isinstance(value, jax.ShapeDtypeStruct):
        return value.update(sharding=sharding)
    return jax.device_put(value, sharding, donate=donate)


def _coerce_partition_axis(value: AxisPolicy | PartitionAxis | dict[str, tp.Any] | None) -> PartitionAxis:
    """Coerce an ``AxisPolicy``, ``PartitionAxis``, dict, or ``None`` into a ``PartitionAxis``."""
    if isinstance(value, AxisPolicy):
        return value.to_partition_axis()
    if value is None:
        return PartitionAxis()
    if isinstance(value, PartitionAxis):
        return copy.deepcopy(value)
    if isinstance(value, dict):
        return PartitionAxis(**value)
    raise TypeError(f"Unsupported partition-axis value: {type(value).__name__}")


def coerce_axis_policy(value: AxisPolicy | PartitionAxis | dict[str, tp.Any] | None) -> AxisPolicy:
    """Normalize any supported axis-policy input to :class:`AxisPolicy`."""
    return value if isinstance(value, AxisPolicy) else AxisPolicy.from_partition_axis(value)


def _normalize_axis_entry(value: tp.Any) -> AxisEntry:
    """Coerce a raw axis entry into ``None``, ``str``, or flattened ``tuple[str, ...]``."""
    if value in (None, EMPTY, "_"):
        return None
    if isinstance(value, list | tuple):
        flattened: list[str] = []
        for item in (_normalize_axis_entry(x) for x in value):
            if item is None:
                continue
            if isinstance(item, tuple):
                flattened.extend(item)
            else:
                flattened.append(item)
        return tuple(flattened) if flattened else None
    if isinstance(value, str):
        normalized = value.strip()
        return None if (not normalized or normalized == EMPTY) else normalized
    raise TypeError(f"Unsupported axis entry: {value!r}")


def _normalize_axes(axes: tp.Iterable[tp.Any]) -> AxisEntries:
    return tuple(_normalize_axis_entry(axis) for axis in axes)


def _normalize_logical_axis_rules(overrides: LogicalAxisRules | None) -> tuple[tuple[str, AxisEntry], ...]:
    if overrides is None:
        return ()
    items = overrides.items() if isinstance(overrides, Mapping) else overrides
    return tuple((str(name), _normalize_axis_entry(axis)) for name, axis in items)


def is_valid_mesh(mesh: OptionalMesh | tp.Any) -> bool:
    """Return whether ``mesh`` is a non-empty JAX/SpectraX mesh."""
    return mesh is not None and not getattr(mesh, "empty", False) and getattr(mesh, "shape", None) is not None


def _query_stage_mesh(*args: tp.Any, arr: tp.Any, stage: int | tuple[int, int] | None) -> StageMesh:
    try:
        candidate = spx.get_current_stage_mesh(*args, arr=arr, stage=stage, raise_error=False)
    except TypeError:
        candidate = spx.get_current_stage_mesh(*args, arr=arr, raise_error=False)
    return candidate if is_valid_mesh(candidate) else None


def resolve_stage_mesh(
    mesh: OptionalMesh = None,
    *,
    arr: tp.Any = None,
    stage: int | tuple[int, int] | None = None,
    fallback_to_context: bool = True,
) -> StageMesh:
    """Resolve the mesh that should own work or buffers in the current MPMD context."""
    if (stage_mesh := _query_stage_mesh(mesh, arr=arr, stage=stage)) is not None:
        return stage_mesh
    if fallback_to_context and (stage_mesh := _query_stage_mesh(arr=arr, stage=stage)) is not None:
        return stage_mesh
    try:
        jax_mesh = spx.to_jax_mesh(mesh)
        if is_valid_mesh(jax_mesh):
            return jax_mesh
    except Exception:
        pass
    return tp.cast(Mesh, mesh) if is_valid_mesh(mesh) else None


def resolve_stage_cache_mesh(mesh: OptionalMesh = None, *, arr: tp.Any = None) -> StageMesh:
    """Resolve the mesh that should own a cache buffer."""
    return resolve_stage_mesh(mesh, arr=arr)


def resolve_array_mesh(arr: tp.Any) -> StageMesh:
    """Resolve a JAX mesh from an array's ``NamedSharding``, if present."""
    sharding = getattr(arr, "sharding", None)
    if isinstance(sharding, NamedSharding) and is_valid_mesh(sharding.mesh):
        return tp.cast(Mesh, sharding.mesh)
    return None


def _mesh_device_fingerprint(mesh: tp.Any) -> tuple[tuple[tp.Any, ...], ...]:
    return tuple(
        (
            getattr(d, "process_index", None),
            getattr(d, "id", None),
            getattr(d, "platform", None),
            getattr(d, "device_kind", None),
        )
        for d in mesh.devices.flat
    )


def mesh_matches(lhs: OptionalMesh | tp.Any, rhs: OptionalMesh | tp.Any) -> bool:
    """Return whether two mesh objects describe the same concrete device mesh."""
    if lhs is rhs:
        return True
    if lhs is None or rhs is None:
        return False
    try:
        return (
            getattr(lhs, "axis_names", None) == getattr(rhs, "axis_names", None)
            and getattr(lhs, "devices", None).shape == getattr(rhs, "devices", None).shape
            and _mesh_device_fingerprint(lhs) == _mesh_device_fingerprint(rhs)
        )
    except Exception:
        return False


def pick_array_mesh(*arrays: tp.Any) -> StageMesh | jax.sharding.AbstractMesh:
    """Pick the first named-sharding mesh from arrays, falling back to the ambient context mesh."""
    for array in arrays:
        if array is not None and (mesh := resolve_array_mesh(array)) is not None:
            return mesh
    return resolve_stage_mesh(spx.get_incontext_mesh(raise_error=False), fallback_to_context=False)


def partition_spec_for_mesh(array: tp.Any, mesh: OptionalMesh | tp.Any) -> PartitionSpec:
    """Return ``array``'s ``PartitionSpec`` when it is placed on ``mesh``, else ``PartitionSpec()``."""
    if array is None:
        return PartitionSpec()
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, NamedSharding) and mesh_matches(sharding.mesh, mesh):
        return sharding.spec
    return PartitionSpec()


def normalize_axis_names(axis: tp.Any) -> tuple[str, ...]:
    """Normalize one axis, many axes, or ``None``/``EMPTY`` into concrete mesh axis names."""
    if axis is None or axis is EMPTY:
        return ()
    if isinstance(axis, (tuple, list)):
        return tuple(str(item) for item in axis if item and item is not EMPTY)
    return (str(axis),)


def axis_index(axis: tp.Any) -> jax.Array:
    """Return a row-major linearized index for one or more mesh axes."""
    axis_names = normalize_axis_names(axis)
    if not axis_names:
        return jnp.int32(0)
    idx = jax.lax.axis_index(axis_names[0]).astype(jnp.int32)
    for axis_name in axis_names[1:]:
        idx = idx * jax.lax.psum(jnp.int32(1), axis_name) + jax.lax.axis_index(axis_name).astype(jnp.int32)
    return idx


def mesh_axis_size(mesh: OptionalMesh | tp.Any, axis_name: tp.Any) -> int:
    """Return the product of mesh sizes for one axis, many axes, or no axis."""
    if axis_name is None or axis_name is EMPTY:
        return 1
    if isinstance(axis_name, (list, tuple)):
        product = 1
        for name in axis_name:
            if name is not None and name is not EMPTY:
                product *= mesh_axis_size(mesh, str(name))
        return max(1, int(product))

    shape = getattr(mesh, "shape", None)
    if shape is None:
        return 1
    try:
        return int(shape[axis_name])
    except Exception:
        pass
    try:
        return int(shape.get(axis_name, 1))
    except Exception:
        return 1


def _mesh_partition_product(mesh: MeshLike, axis_spec: AxisEntry) -> int:
    return mesh_partition_product(mesh, axis_spec)


def mesh_partition_product(mesh: MeshLike, axis_spec: AxisEntry) -> int:
    """Return shard multiplicity implied by a ``PartitionSpec`` entry."""
    return mesh_axis_size(mesh, axis_spec)


def coerce_partition_spec(spec: tp.Any) -> PartitionSpec | None:
    """Coerce a ``PartitionSpec`` or tuple/list into a ``PartitionSpec``."""
    if isinstance(spec, PartitionSpec):
        return spec
    if isinstance(spec, (tuple, list)):
        try:
            return PartitionSpec(*tuple(spec))
        except Exception:
            return None
    return None


def _resolve_named_sharding_mesh(mesh: MeshLike) -> tuple[Mesh, MpMdMesh | None]:
    """Split a mesh wrapper into ``(jax_mesh, optional_mpmd_mesh)``."""
    if isinstance(mesh, spx.SpxMesh):
        return mesh.jax_mesh, mesh.mpmd_mesh
    if isinstance(mesh, MpMdMesh):
        return mesh.jax_mesh, mesh
    return tp.cast(Mesh, mesh), None


def _stage_local_mesh(
    mesh: MeshLike,
    metadata: dict[str, tp.Any] | None,
    *,
    stage_rank_resolver: StageRankResolver | None = None,
) -> Mesh:
    """Return the stage-local submesh implied by ``metadata`` on MPMD meshes, or the full JAX mesh."""
    base_mesh, mpmd_mesh = _resolve_named_sharding_mesh(mesh)
    assignment = metadata_stage_assignment(metadata)
    if assignment is None or mpmd_mesh is None:
        return base_mesh
    owner = (
        stage_rank_resolver(assignment, mpmd_mesh.mpmd_dim)
        if stage_rank_resolver is not None
        else resolve_stage_rank(assignment, mpmd_mesh.mpmd_dim)
    )
    return base_mesh if owner is None else mpmd_mesh.submesh(owner)


def is_mpmd_mesh(mesh: OptionalMesh) -> bool:
    """Return whether ``mesh`` is a SpectraX MPMD mesh wrapper."""
    if mesh is None:
        return False
    if isinstance(mesh, spx.SpxMesh):
        return bool(mesh.is_mpmd)
    return isinstance(mesh, MpMdMesh)


def sanitize_partition_spec_for_shape(spec: tp.Any, shape: tuple[int, ...], mesh: MeshLike) -> tp.Any:
    """Drop unknown or non-divisible sharding axes for a concrete tensor shape."""
    pspec = coerce_partition_spec(spec)
    if pspec is None:
        return spec

    axes = list(tuple(pspec))
    changed = len(axes) > len(shape)
    if changed:
        axes = axes[: len(shape)]
    mesh_shape = getattr(mesh, "shape", None)

    def _mesh_has_axis(axis_name: tp.Any) -> bool:
        if axis_name is None or axis_name is EMPTY or mesh_shape is None:
            return True
        if hasattr(mesh_shape, "__contains__"):
            try:
                if axis_name in mesh_shape or str(axis_name) in mesh_shape:
                    return True
            except Exception:
                pass
        for key in (axis_name, str(axis_name)):
            try:
                mesh_shape[key]
                return True
            except Exception:
                continue
        return False

    def _drop_missing_mesh_axes(axis_spec: tp.Any) -> tuple[tp.Any, bool]:
        if axis_spec is None or axis_spec is EMPTY or axis_spec is PartitionSpec.UNCONSTRAINED:
            return axis_spec, False
        if isinstance(axis_spec, tuple):
            kept = tuple(axis for axis in axis_spec if _mesh_has_axis(axis))
            if kept == axis_spec:
                return axis_spec, False
            return (None if not kept else (kept[0] if len(kept) == 1 else kept)), True
        return (None, True) if not _mesh_has_axis(axis_spec) else (axis_spec, False)

    def _fit_compound_axis_to_dim(axis_spec: tp.Any, dim: int) -> tuple[tp.Any, bool]:
        if not isinstance(axis_spec, tuple):
            return None, True
        selected: set[tp.Any] = set()
        running_product = 1
        for candidate in sorted(axis_spec, key=lambda axis: int(_mesh_partition_product(mesh, axis)), reverse=True):
            shard_factor = int(_mesh_partition_product(mesh, candidate))
            if shard_factor <= 1:
                selected.add(candidate)
            elif int(dim) % (running_product * shard_factor) == 0:
                selected.add(candidate)
                running_product *= shard_factor
        kept = tuple(axis for axis in axis_spec if axis in selected)
        if not kept:
            return None, True
        fitted = kept[0] if len(kept) == 1 else kept
        return fitted, fitted != axis_spec

    for dim_index, axis_spec in enumerate(axes):
        if axis_spec is None:
            continue
        filtered, axis_changed = _drop_missing_mesh_axes(axis_spec)
        if axis_changed:
            axes[dim_index] = axis_spec = filtered
            changed = True
        if axis_spec is None:
            continue
        shard_factor = _mesh_partition_product(mesh, axis_spec)
        if shard_factor > 1 and int(shape[dim_index]) % shard_factor != 0:
            fitted, fit_changed = _fit_compound_axis_to_dim(axis_spec, int(shape[dim_index]))
            axes[dim_index] = None if (not fit_changed and fitted is axis_spec) else fitted
            changed = True

    return PartitionSpec(*axes) if changed else pspec


def sanitize_sharding_axes_for_shape(
    *,
    mesh: MeshLike,
    runtime_sharding_resolver: tp.Any,
    axes: tp.Sequence[object | None],
    mode: tp.Any,
    shape: tuple[int, ...],
) -> tuple[object | None, ...]:
    """Drop logical axes whose resolved mesh sharding cannot divide ``shape``."""
    spec = runtime_sharding_resolver.resolve(axes=axes, mode=mode, shape=shape)
    return tuple(
        logical_axis
        if (logical_axis is None or axis_spec is None or int(dim) % mesh_partition_product(mesh, axis_spec) == 0)
        else None
        for logical_axis, axis_spec, dim in zip(axes, spec, shape, strict=False)
    )


def _flatten_mapping(tree: tp.Any, prefix: tuple[tp.Any, ...] = ()) -> dict[tuple[tp.Any, ...], tp.Any]:
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat: dict[tuple[tp.Any, ...], tp.Any] = {}
    for key, value in tree.items():
        flat.update(_flatten_mapping(value, (*prefix, key)))
    return flat


def _unflatten_mapping(flat: Mapping[tuple[tp.Any, ...], tp.Any]) -> dict[tp.Any, tp.Any]:
    root: dict[tp.Any, tp.Any] = {}
    for path, value in flat.items():
        cursor = root
        for key in path[:-1]:
            cursor = cursor.setdefault(key, {})
        if path:
            cursor[path[-1]] = value
    return root


def sanitize_partition_specs_for_shape_tree(
    partition_specs: tp.Any,
    shape_tree: tp.Any,
    mesh: MeshLike,
) -> tuple[tp.Any, int]:
    """Sanitize a ``PartitionSpec`` PyTree against concrete tensor shapes, returning ``(tree, count)``."""
    adjusted = {"count": 0}

    def _sanitize(spec: tp.Any, shape_obj: tp.Any) -> tp.Any:
        if not isinstance(spec, PartitionSpec) or not hasattr(shape_obj, "shape"):
            return spec
        safe_spec = sanitize_partition_spec_for_shape(spec=spec, shape=tuple(shape_obj.shape), mesh=mesh)
        if safe_spec != spec:
            adjusted["count"] += 1
        return safe_spec

    try:
        return jax.tree_util.tree_map(_sanitize, partition_specs, shape_tree), adjusted["count"]
    except Exception:
        flat_specs = _flatten_mapping(partition_specs)
        flat_shapes = _flatten_mapping(shape_tree)
        adjusted_count = 0
        for key, spec in flat_specs.items():
            if not isinstance(spec, PartitionSpec):
                continue
            shape = tuple(getattr(flat_shapes.get(key), "shape", ()))
            if not shape:
                continue
            safe_spec = sanitize_partition_spec_for_shape(spec=spec, shape=shape, mesh=mesh)
            if safe_spec != spec:
                flat_specs[key] = safe_spec
                adjusted_count += 1
        return (partition_specs, 0) if adjusted_count == 0 else (_unflatten_mapping(flat_specs), adjusted_count)


def pick_mesh(*, partition_manager: tp.Any | None = None, mesh: OptionalMesh = None) -> StageMesh:
    """Pick the best mesh from an explicit mesh, resolver-like object, or ambient context."""
    if (candidate := resolve_stage_mesh(mesh, fallback_to_context=False)) is not None:
        return candidate
    if partition_manager is not None:
        for attr_name in ("mesh", "_mesh", "device_mesh"):
            if (
                candidate := resolve_stage_mesh(getattr(partition_manager, attr_name, None), fallback_to_context=False)
            ) is not None:
                return candidate
    return resolve_stage_mesh(spx.get_incontext_mesh(raise_error=False), fallback_to_context=False)


def resolve_safe_sharding(
    *,
    axes: tp.Any,
    shape: tuple[int, ...],
    runtime_sharding_resolver: tp.Any | None = None,
    axis_policy: tp.Any | None = None,
    partition_manager: tp.Any | None = None,
    mesh: OptionalMesh = None,
    mode: str = MODE_TRAIN,
) -> tp.Any:
    """Resolve sharding axes through :class:`RuntimeShardingResolver` with partition-manager fallback."""
    mesh_obj = pick_mesh(partition_manager=runtime_sharding_resolver or partition_manager, mesh=mesh)
    resolver = coerce_runtime_sharding_resolver(
        runtime_sharding_resolver if runtime_sharding_resolver is not None else axis_policy,
        mesh=mesh_obj,
    )
    try:
        return resolver.resolve(axes=axes, mode=mode, shape=shape)
    except Exception:
        if partition_manager is None or not hasattr(partition_manager, "resolve"):
            return axes
        resolved = partition_manager.resolve(axes=axes, mode=mode, shape=shape)
        return (
            resolved
            if mesh_obj is None
            else sanitize_partition_spec_for_shape(spec=resolved, shape=shape, mesh=mesh_obj)
        )


@dataclasses.dataclass(frozen=True, slots=True)
class TensorLayout:
    """Semantic sharding layout supporting compound per-dimension axis entries."""

    axes: AxisEntries
    mode: str | int = MODE_TRAIN

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", _normalize_axes(self.axes))

    @classmethod
    def from_any(cls, value: tp.Any) -> TensorLayout | None:
        """Coerce a ``TensorLayout``, dict, namedtuple, sequence, or ``(axes, mode)`` object."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(axes=value.get("axes", ()), mode=value.get("mode", MODE_TRAIN))
        if (
            (isinstance(value, tuple) and hasattr(value, "_fields"))
            or (isinstance(value, type) and issubclass(value, tuple) and hasattr(value, "_fields"))
            or (hasattr(value, "axes") and hasattr(value, "mode"))
        ):
            return cls(axes=value.axes, mode=value.mode)
        if isinstance(value, list | tuple):
            return cls(axes=value)
        return None

    def to_dict(self) -> dict[str, tp.Any]:
        """Return a serializable dict with ``axes`` and ``mode``."""
        return {"axes": self.axes, "mode": self.mode}

    def as_spectrax_sharding(self) -> spx.Sharding:
        """Convert this layout to a native :class:`spx.Sharding`."""
        return spx.Sharding(axis_names=self.axes)


def sharding_for_layout(layout: TensorLayout | tp.Any) -> spx.Sharding | None:
    """Return native SpectraX sharding for train-time parameter layouts."""
    tensor_layout = TensorLayout.from_any(layout)
    if tensor_layout is None or tensor_layout.mode != MODE_TRAIN:
        return None
    return tensor_layout.as_spectrax_sharding()


def metadata_for_layout(
    layout: TensorLayout | tp.Any,
    *,
    pipeline_stage: tuple[int, int] | None = None,
) -> dict[str, tp.Any]:
    """Build variable metadata for a persistent parameter layout."""
    stage_assignment = pipeline_stage if pipeline_stage is not None else current_stage_assignment()
    metadata: dict[str, tp.Any] = {}
    if stage_assignment is not None:
        metadata[PIPELINE_STAGE_METADATA_KEY] = stage_assignment
    tensor_layout = TensorLayout.from_any(layout)
    if tensor_layout is not None:
        if tensor_layout.mode == MODE_TRAIN:
            metadata["sharding"] = tensor_layout.as_spectrax_sharding()
        else:
            metadata["tensor_layout"] = tensor_layout
    return metadata


def _coerce_spx_sharding(sharding: tp.Any) -> tp.Any:
    if isinstance(sharding, dict):
        return spx.Sharding(
            axis_names=tuple(sharding["axis_names"]) if sharding.get("axis_names") is not None else None,
            mesh_axes=tuple(sharding["mesh_axes"]) if sharding.get("mesh_axes") is not None else None,
        )
    return sharding


def _sharding_axis_names_from_metadata(metadata: Mapping[str, tp.Any]) -> tp.Any | None:
    sharding = _coerce_spx_sharding(metadata.get("sharding"))
    if isinstance(sharding, spx.Sharding) and sharding.axis_names is not None:
        return sharding.axis_names
    return metadata.get("axis_names")


def _metadata_has_compound_axis_names(metadata: Mapping[str, tp.Any]) -> bool:
    axis_names = _sharding_axis_names_from_metadata(metadata)
    if axis_names is None:
        return False
    try:
        return any(isinstance(axis, list | tuple) for axis in axis_names if axis is not None)
    except TypeError:
        return False


def _make_jit_key_user_context(name: str, default_value: bool = False) -> tuple[tp.Any, tp.Any]:
    """Build a JAX ``include_in_jit_key=True`` user context (or legacy xla_client fallback)."""
    try:
        return jax.make_user_context(default_value=default_value), None
    except AttributeError:  # pragma: no cover - older JAX fallback
        pass
    try:
        from jax._src.lib import xla_client as _xla_client

        return None, _xla_client._xla.config.Config(name, default_value, include_in_jit_key=True)
    except Exception:  # pragma: no cover - defensive fallback
        return None, None


@contextmanager
def _enter_jit_key_context(user_ctx: tp.Any, legacy_state: tp.Any, value: bool) -> tp.Iterator[None]:
    """Activate ``user_ctx`` via its public context manager, or fall back to legacy xla_client state."""
    if user_ctx is not None:
        with user_ctx(value):
            yield
        return
    if legacy_state is not None:
        previous_state = legacy_state.swap_local(value)
        try:
            yield
        finally:
            legacy_state.set_local(previous_state)
        return
    yield


@contextmanager
def _scoped_bool_jit_flag(
    var: contextvars.ContextVar[bool],
    user_ctx: tp.Any,
    legacy_state: tp.Any,
    enabled: bool,
) -> tp.Iterator[bool]:
    flag = bool(enabled)
    token = var.set(flag)
    try:
        with _enter_jit_key_context(user_ctx, legacy_state, flag):
            yield flag
    finally:
        var.reset(token)


_decode_mode_specs_var: contextvars.ContextVar[bool] = contextvars.ContextVar("easydel_decode_mode_specs", default=False)
_JAX_DECODE_MODE_SPECS, _DECODE_MODE_SPECS_LEGACY_STATE = _make_jit_key_user_context(
    "easydel_decode_mode_specs_state", default_value=False
)


@contextmanager
def decode_mode_specs(enabled: bool = True) -> tp.Iterator[bool]:
    """Pin all sharding-mode resolution to ``MODE_DECODE`` and mirror into the JAX JIT cache key."""
    with _scoped_bool_jit_flag(
        _decode_mode_specs_var, _JAX_DECODE_MODE_SPECS, _DECODE_MODE_SPECS_LEGACY_STATE, enabled
    ) as flag:
        yield flag


def inference_mode_forces_decode() -> bool:
    """Return whether an enclosing :func:`decode_mode_specs` scope is active."""
    return _decode_mode_specs_var.get()


_inference_mode_forces_decode = inference_mode_forces_decode


_single_token_rows_var: contextvars.ContextVar[bool] = contextvars.ContextVar("easydel_single_token_rows", default=False)
_JAX_SINGLE_TOKEN_ROWS, _SINGLE_TOKEN_ROWS_LEGACY_STATE = _make_jit_key_user_context(
    "easydel_single_token_rows_state", default_value=False
)


@dataclasses.dataclass(slots=True)
class SingleTokenRowsQueries:
    """Records whether traced code queried :func:`inference_mode_single_token_rows`."""

    asked: bool = False


_single_token_rows_queries_var: contextvars.ContextVar[SingleTokenRowsQueries | None] = contextvars.ContextVar(
    "easydel_single_token_rows_queries", default=None
)


@contextmanager
def single_token_rows(enabled: bool = True) -> tp.Iterator[bool]:
    """Promise that every row in the traced step holds at most one token, mirrored into the JAX JIT key."""
    with _scoped_bool_jit_flag(
        _single_token_rows_var, _JAX_SINGLE_TOKEN_ROWS, _SINGLE_TOKEN_ROWS_LEGACY_STATE, enabled
    ) as flag:
        yield flag


def inference_mode_single_token_rows() -> bool:
    """Return whether an enclosing :func:`single_token_rows` scope is active, recording the query if tracked."""
    queries = _single_token_rows_queries_var.get()
    if queries is not None:
        queries.asked = True
    return _single_token_rows_var.get()


@contextmanager
def record_single_token_rows_queries() -> tp.Iterator[SingleTokenRowsQueries]:
    """Scope recording whether code inside it called :func:`inference_mode_single_token_rows`."""
    queries = SingleTokenRowsQueries()
    token = _single_token_rows_queries_var.set(queries)
    try:
        yield queries
    finally:
        _single_token_rows_queries_var.reset(token)


@dataclasses.dataclass(frozen=True, slots=True)
class AxisPolicy:
    """Immutable wrapper around :class:`PartitionAxis` exposing EasyDeL's logical axis vocabulary."""

    partition_axis: PartitionAxis = dataclasses.field(default_factory=PartitionAxis, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "partition_axis", _coerce_partition_axis(self.partition_axis))

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self.partition_axis, name)

    @classmethod
    def from_partition_axis(cls, value: PartitionAxis | dict[str, tp.Any] | None) -> AxisPolicy:
        """Build an :class:`AxisPolicy` from a :class:`PartitionAxis`, dict, or ``None``."""
        return cls(partition_axis=_coerce_partition_axis(value))

    @classmethod
    def from_dict(cls, value: dict[str, tp.Any]) -> AxisPolicy:
        """Build an :class:`AxisPolicy` from a dict of :class:`PartitionAxis` overrides."""
        return cls.from_partition_axis(value)

    @classmethod
    def from_any(cls, value: AxisPolicy | PartitionAxis | dict[str, tp.Any] | None) -> AxisPolicy:
        """Coerce any supported axis-policy input into an :class:`AxisPolicy`."""
        return coerce_axis_policy(value)

    def to_partition_axis(self) -> PartitionAxis:
        """Return a deep copy of the underlying :class:`PartitionAxis`."""
        return copy.deepcopy(self.partition_axis)

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize the underlying :class:`PartitionAxis` to a deep-copied dict."""
        return {
            field.name: copy.deepcopy(getattr(self.partition_axis, field.name))
            for field in dataclasses.fields(self.partition_axis)
        }

    def resolve_axis(self, axes: tp.Sequence[str | None], mode: str) -> list[tp.Any]:
        """Delegate logical axis resolution to the wrapped :class:`PartitionAxis`."""
        return self.partition_axis.resolve_axis(axes=axes, mode=mode)

    def resolve_spec(self, axes: tp.Sequence[str | None], mode: str) -> PartitionSpec:
        """Resolve a logical-axis sequence into a :class:`PartitionSpec`."""
        return self.partition_axis.resolve_spec(axes=axes, mode=mode)

    def logical_axis_rule_pairs(
        self,
        *,
        mode: str = MODE_TRAIN,
        overrides: LogicalAxisRules | None = None,
    ) -> tuple[tuple[str, AxisEntry], ...]:
        """Return SpectraX logical-axis rules for canonical and semantic aliases, preserving compound axes."""
        rules: dict[str, AxisEntry] = {axis_name: axis_name for axis_name in CANONICAL_MESH_AXIS_NAMES}
        for semantic_axis in _SIMPLE_SEMANTIC_AXES:
            try:
                resolved = self.partition_axis.resolve_axis([semantic_axis], mode=mode)[0]
            except Exception:
                continue
            rules[str(semantic_axis)] = _normalize_axis_entry(resolved)
        rules.update(dict(_normalize_logical_axis_rules(overrides)))
        return tuple(rules.items())


@dataclasses.dataclass(frozen=True, slots=True)
class PipelineStageRankResolver:
    """Resolve layer-stage metadata with EasyDeL's virtual PP layout."""

    physical_stages: int
    virtual_stages: int = 1
    layout: str = "loop"

    def __call__(self, assignment: tuple[int, int] | None, mpmd_dim: int) -> int | None:
        """Map a ``(current, total)`` stage hint to a physical PP rank."""
        if assignment is None:
            return None
        physical = int(mpmd_dim or self.physical_stages)
        if physical <= 1:
            return 0
        current, total = assignment
        if total <= physical or self.virtual_stages <= 1:
            return resolve_stage_rank((current, total), physical)
        logical_stages = max(physical, physical * int(self.virtual_stages))
        logical = resolve_stage_rank((current, total), logical_stages)
        return None if logical is None else self.logical_to_physical(logical, physical)

    def logical_to_physical(self, logical_stage: int, physical_stages: int | None = None) -> int:
        """Map one logical virtual stage to its physical rank."""
        physical = int(physical_stages or self.physical_stages)
        if physical <= 1:
            return 0
        logical = int(logical_stage)
        if self.layout == "contiguous":
            return min(physical - 1, logical // max(1, int(self.virtual_stages)))
        if self.layout == "interleaved":
            return logical % physical
        offset = logical % physical
        return offset if (logical // physical) % 2 == 0 else physical - 1 - offset


@dataclasses.dataclass(frozen=True, slots=True)
class RuntimeShardingResolver:
    """Stateless resolver lowering semantic/metadata sharding declarations to concrete JAX shardings."""

    axis_policy: AxisPolicy
    mesh: OptionalMesh = None
    stage_rank_resolver: StageRankResolver | None = None

    def with_mesh(self, mesh: OptionalMesh) -> RuntimeShardingResolver:
        """Return a copy bound to ``mesh``."""
        return dataclasses.replace(self, mesh=mesh)

    def with_stage_rank_resolver(self, resolver: StageRankResolver | None) -> RuntimeShardingResolver:
        """Return a copy using ``resolver`` for pipeline-stage metadata."""
        return dataclasses.replace(self, stage_rank_resolver=resolver)

    @property
    def paxis(self) -> PartitionAxis:
        """Return a deep copy of the underlying :class:`PartitionAxis`."""
        return self.axis_policy.to_partition_axis()

    def _resolve_mode(
        self,
        *,
        mode: str | int | object,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        layout_mode: str | int = MODE_TRAIN,
    ) -> str:
        if _inference_mode_forces_decode():
            return MODE_DECODE
        selected_mode = layout_mode if mode is NOT_GIVEN else mode
        if isinstance(selected_mode, int):
            if shape is NOT_GIVEN:
                raise ValueError("shape is required when resolving a dynamic sharding mode.")
            return MODE_DECODE if shape[selected_mode] == 1 else MODE_TRAIN
        return tp.cast(str, selected_mode)

    def logical_axis_rule_pairs(
        self,
        *,
        mode: str | int | object = MODE_TRAIN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        overrides: LogicalAxisRules | None = None,
    ) -> tuple[tuple[str, AxisEntry], ...]:
        """Materialize logical-axis rule pairs for the resolved mode, stripping active DP vmap axis."""
        resolved_mode = self._resolve_mode(mode=mode, shape=shape, layout_mode=MODE_TRAIN)
        pairs = self.axis_policy.logical_axis_rule_pairs(mode=resolved_mode, overrides=overrides)
        if (dp_ax := active_dp_spmd_axis()) is not None:
            pairs = tuple((k, _strip_compound_axis_entry(v, dp_ax)) for k, v in pairs)
        return pairs

    @contextmanager
    def logical_axis_rules(
        self,
        *,
        mode: str | int | object = MODE_TRAIN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        overrides: LogicalAxisRules | None = None,
    ) -> Iterator[Mapping[str, object]]:
        """Open a SpectraX logical-axis-rules scope derived from ``axis_policy``."""
        with spx_logical_axis_rules(self.logical_axis_rule_pairs(mode=mode, shape=shape, overrides=overrides)):
            yield spx_current_axis_rules()

    def _sanitize_spec(
        self,
        spec: PartitionSpec,
        *,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec:
        if (dp_ax := active_dp_spmd_axis()) is not None:
            spec = strip_compound_axis_from_spec(spec, dp_ax)
        active_mesh = self.mesh if mesh is None else mesh
        if active_mesh is None or shape is NOT_GIVEN:
            return spec
        base_mesh, _ = _resolve_named_sharding_mesh(active_mesh)
        safe_spec = sanitize_partition_spec_for_shape(spec=spec, shape=shape, mesh=base_mesh)
        _record_sharding_adjustment(spec, safe_spec)
        return safe_spec

    def _resolve_axis_name_entry(self, axis: tp.Any, mode: str) -> AxisEntry:
        normalized = _normalize_axis_entry(axis)
        if normalized is None:
            return None

        def _resolve_one(name: str) -> AxisEntry:
            if name in CANONICAL_MESH_AXIS_NAMES:
                return name
            try:
                resolved = self.axis_policy.resolve_axis([name], mode=mode)[0]
            except Exception:
                return None
            if resolved is None or resolved == EMPTY or resolved is NOT_GIVEN:
                return None
            if isinstance(resolved, (tuple, list)):
                axes = tuple(str(item) for item in resolved if item is not None and item != EMPTY)
                return None if not axes else (axes[0] if len(axes) == 1 else axes)
            return str(resolved)

        if isinstance(normalized, tuple):
            resolved_parts: list[str] = []
            for item in normalized:
                entry = _resolve_one(item)
                if entry is None:
                    continue
                if isinstance(entry, tuple):
                    resolved_parts.extend(str(x) for x in entry if x is not None)
                else:
                    resolved_parts.append(str(entry))
            resolved_axes = tuple(resolved_parts)
            return None if not resolved_axes else (resolved_axes[0] if len(resolved_axes) == 1 else resolved_axes)
        return _resolve_one(normalized)

    def _partition_spec_for_axis_names(self, axes: tp.Iterable[tp.Any], mode: str) -> PartitionSpec:
        return PartitionSpec(*(self._resolve_axis_name_entry(axis, mode) for axis in axes))

    def partition_spec_for_layout(
        self,
        layout: tp.Any,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec:
        """Alias of :meth:`resolve_layout` returning a sanitized :class:`PartitionSpec`."""
        return self.resolve_layout(layout=layout, mode=mode, shape=shape, mesh=mesh)

    def resolve_layout(
        self,
        layout: tp.Any,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec:
        """Resolve a ``PartitionSpec``, ``TensorLayout``, ``spx.Sharding``, or axis sequence to a sanitized spec."""
        if isinstance(layout, PartitionSpec):
            return self._sanitize_spec(layout, shape=shape, mesh=mesh)
        if (tensor_layout := TensorLayout.from_any(layout)) is not None:
            resolved_mode = self._resolve_mode(mode=mode, shape=shape, layout_mode=tensor_layout.mode)
            return self._sanitize_spec(
                self._partition_spec_for_axis_names(tensor_layout.axes, resolved_mode), shape=shape, mesh=mesh
            )
        if isinstance(layout, spx.Sharding):
            if layout.mesh_axes is not None:
                return self._sanitize_spec(PartitionSpec(*layout.mesh_axes), shape=shape, mesh=mesh)
            if layout.axis_names is not None:
                resolved_mode = self._resolve_mode(mode=mode, shape=shape, layout_mode=MODE_TRAIN)
                return self._sanitize_spec(
                    self._partition_spec_for_axis_names(layout.axis_names, resolved_mode), shape=shape, mesh=mesh
                )
            return PartitionSpec()
        if isinstance(layout, list | tuple):
            resolved_mode = self._resolve_mode(mode=mode, shape=shape, layout_mode=MODE_TRAIN)
            return self._sanitize_spec(
                self._partition_spec_for_axis_names(layout, resolved_mode), shape=shape, mesh=mesh
            )
        raise TypeError(f"Unsupported sharding layout: {layout!r}")

    def named_sharding_for_layout(
        self,
        layout: tp.Any,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
        metadata: dict[str, tp.Any] | None = None,
    ) -> NamedSharding:
        """Build a :class:`NamedSharding` for ``layout``, honoring stage-local meshes from ``metadata``."""
        active_mesh = self.mesh if mesh is None else mesh
        if active_mesh is None:
            raise ValueError("A mesh is required to build NamedSharding.")
        stage_mesh = _stage_local_mesh(active_mesh, metadata, stage_rank_resolver=self.stage_rank_resolver)
        spec = self.partition_spec_for_layout(layout=layout, mode=mode, shape=shape, mesh=stage_mesh)
        return self.named_sharding_for_spec(spec, shape=shape, mesh=stage_mesh)

    def resolve_metadata(
        self,
        metadata: dict[str, tp.Any] | None,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec | None:
        """Resolve parameter metadata (``tensor_layout`` > ``sharding`` > ``axis_names``) to a ``PartitionSpec``."""
        if not metadata:
            return None
        if (tensor_layout := metadata.get("tensor_layout")) is not None:
            return self.resolve_layout(tensor_layout, mode=mode, shape=shape, mesh=mesh)
        if (sharding := _coerce_spx_sharding(metadata.get("sharding"))) is not None:
            return self.resolve_layout(sharding, mode=mode, shape=shape, mesh=mesh)
        if (axis_names := metadata.get("axis_names")) is not None:
            return self.resolve_layout(tuple(axis_names), mode=mode, shape=shape, mesh=mesh)
        return None

    def partition_spec_for_metadata(
        self,
        metadata: dict[str, tp.Any] | None,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec | None:
        """Alias of :meth:`resolve_metadata`."""
        return self.resolve_metadata(metadata=metadata, mode=mode, shape=shape, mesh=mesh)

    def named_sharding_for_metadata(
        self,
        metadata: dict[str, tp.Any] | None,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> NamedSharding | None:
        """Build a stage-aware :class:`NamedSharding` from parameter metadata."""
        active_mesh = self.mesh if mesh is None else mesh
        if not metadata or active_mesh is None:
            return None
        if metadata.get("tensor_layout") is not None:
            return self.named_sharding_for_layout(
                metadata["tensor_layout"], mode=mode, shape=shape, mesh=active_mesh, metadata=metadata
            )
        spec = self.partition_spec_for_metadata(metadata, mode=mode, shape=shape, mesh=active_mesh)
        if spec is None:
            return None
        return self.named_sharding_for_spec(
            spec,
            shape=shape,
            mesh=_stage_local_mesh(active_mesh, metadata, stage_rank_resolver=self.stage_rank_resolver),
        )

    def partition_spec_for_variable(
        self,
        var: spx.Variable,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> PartitionSpec | None:
        """Resolve a SpectraX variable to a sanitized :class:`PartitionSpec`."""
        active_mesh = self.mesh if mesh is None else mesh
        if (
            var.metadata.get("tensor_layout") is None
            and active_mesh is not None
            and not _metadata_has_compound_axis_names(var.metadata)
        ):
            value = getattr(var, "value", None)
            value_shape = tuple(value.shape) if hasattr(value, "shape") else shape
            resolved_mode = self._resolve_mode(mode=mode, shape=value_shape, layout_mode=MODE_TRAIN)
            try:
                with self.logical_axis_rules(mode=resolved_mode, shape=value_shape):
                    named = var.named_sharding(active_mesh)
                return (
                    named.spec
                    if value_shape is NOT_GIVEN
                    else self._sanitize_spec(named.spec, shape=value_shape, mesh=named.mesh)
                )
            except Exception:
                pass

        if (resolved := self.resolve_metadata(var.metadata, mode=mode, shape=shape, mesh=mesh)) is not None:
            return resolved
        value = getattr(var, "value", None)
        if value is not None and isinstance(sharding := getattr(value, "sharding", None), NamedSharding):
            return self._sanitize_spec(sharding.spec, shape=tuple(value.shape), mesh=mesh)
        return None

    def named_sharding_for_spec(
        self,
        spec: PartitionSpec,
        *,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> NamedSharding:
        """Wrap a sanitized :class:`PartitionSpec` in a :class:`NamedSharding`."""
        active_mesh = self.mesh if mesh is None else mesh
        if active_mesh is None:
            raise ValueError("A mesh is required to build NamedSharding.")
        base_mesh, _ = _resolve_named_sharding_mesh(active_mesh)
        return NamedSharding(base_mesh, self._sanitize_spec(spec, shape=shape, mesh=base_mesh))

    def named_sharding_for_variable(
        self,
        var: spx.Variable,
        *,
        mode: str | int | object = NOT_GIVEN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        mesh: OptionalMesh = None,
    ) -> NamedSharding | None:
        """Build a stage-aware :class:`NamedSharding` for a SpectraX variable."""
        active_mesh = self.mesh if mesh is None else mesh
        if active_mesh is None:
            return None
        stage_mesh = _stage_local_mesh(active_mesh, var.metadata, stage_rank_resolver=self.stage_rank_resolver)
        if var.metadata.get("tensor_layout") is None:
            resolved_mode = self._resolve_mode(mode=mode, shape=shape, layout_mode=MODE_TRAIN)
            try:
                with self.logical_axis_rules(mode=resolved_mode, shape=shape):
                    named = var.named_sharding(active_mesh)
                if shape is NOT_GIVEN:
                    return tp.cast(NamedSharding, named)
                return self.named_sharding_for_spec(named.spec, shape=shape, mesh=stage_mesh)
            except Exception:
                pass
        spec = self.partition_spec_for_variable(var, mode=mode, shape=shape, mesh=active_mesh)
        return None if spec is None else self.named_sharding_for_spec(spec, shape=shape, mesh=stage_mesh)

    def resolve(
        self,
        axes: tp.Sequence[str | None] | tp.Any = NOT_GIVEN,
        mode: str | int | object = NOT_GIVEN,
        dynamic_axes: tp.Any = NOT_GIVEN,
        shape: tp.Sequence[int] | object = NOT_GIVEN,
    ) -> PartitionSpec:
        """Resolve logical ``axes``+``mode`` or a ``dynamic_axes`` layout into a :class:`PartitionSpec`."""
        if dynamic_axes is NOT_GIVEN and axes is not NOT_GIVEN:
            if (
                (isinstance(axes, tuple) and hasattr(axes, "_fields"))
                or (isinstance(axes, type) and issubclass(axes, tuple) and hasattr(axes, "_fields"))
                or (hasattr(axes, "axes") and hasattr(axes, "mode"))
            ):
                dynamic_axes, axes = axes, NOT_GIVEN

        shape_tuple = tuple(shape) if shape is not NOT_GIVEN else NOT_GIVEN
        if axes is NOT_GIVEN or mode is NOT_GIVEN:
            if dynamic_axes is NOT_GIVEN:
                raise ValueError("if axes or mode is empty you should provide dynamic axes")
            tensor_layout = TensorLayout.from_any(dynamic_axes)
            if tensor_layout is None:
                raise ValueError("dynamic_axes must be a TensorLayout-compatible object")
            return self.resolve_layout(tensor_layout, mode=tensor_layout.mode, shape=shape_tuple, mesh=self.mesh)
        return self.resolve_layout(axes, mode=mode, shape=shape_tuple, mesh=self.mesh)

    def shard(
        self,
        x: jax.Array,
        axes: tp.Sequence[str | None] | tp.Any = NOT_GIVEN,
        mode: str | int | object = NOT_GIVEN,
        dynamic_axes: tp.Any = NOT_GIVEN,
        auto_correct: bool = True,
    ) -> jax.Array:
        """Apply a sharding constraint to ``x`` using the resolved partition spec."""
        spec = self.resolve(axes=axes, mode=mode, dynamic_axes=dynamic_axes, shape=tuple(x.shape))
        if auto_correct:
            spec = self._sanitize_spec(spec, shape=tuple(x.shape))
        return tp.cast(jax.Array, spx.with_sharding_constraint(x, spec, mesh=self.mesh))


def coerce_runtime_sharding_resolver(
    value: RuntimeShardingResolver | AxisPolicy | PartitionAxis | dict[str, tp.Any] | None = None,
    *,
    mesh: OptionalMesh = None,
) -> RuntimeShardingResolver:
    """Normalize supported sharding inputs to a :class:`RuntimeShardingResolver`."""
    if isinstance(value, RuntimeShardingResolver):
        return value.with_mesh(mesh if mesh is not None else value.mesh)

    inferred_mesh = mesh if mesh is not None else getattr(value, "mesh", None)
    stage_rank_resolver = getattr(value, "stage_rank_resolver", None)
    axis_source = value
    for attr_name in ("axis_policy", "partition_axis", "paxis"):
        if (candidate := getattr(value, attr_name, None)) is not None:
            axis_source = candidate
            break
    return RuntimeShardingResolver(
        axis_policy=coerce_axis_policy(axis_source),
        mesh=inferred_mesh,
        stage_rank_resolver=stage_rank_resolver,
    )


@contextmanager
def logical_axis_rules(
    value: RuntimeShardingResolver | AxisPolicy | PartitionAxis | dict[str, tp.Any] | None = None,
    *,
    mesh: OptionalMesh = None,
    mode: str | int | object = MODE_TRAIN,
    shape: tuple[int, ...] | object = NOT_GIVEN,
    overrides: LogicalAxisRules | None = None,
) -> Iterator[Mapping[str, object]]:
    """Open a SpectraX logical-axis-rules scope derived from EasyDeL sharding config."""
    resolver = coerce_runtime_sharding_resolver(value, mesh=mesh)
    with resolver.logical_axis_rules(mode=mode, shape=shape, overrides=overrides) as active_rules:
        yield active_rules


def replicated_named_sharding(mesh: MeshLike) -> jax.sharding.NamedSharding:
    """Return a fully-replicated ``NamedSharding`` for ``mesh``."""
    jax_mesh = mesh.jax_mesh if hasattr(mesh, "jax_mesh") else mesh
    return jax.sharding.NamedSharding(jax_mesh, PartitionSpec())


def replicate_on_array_mesh(value: jax.Array, reference: jax.Array) -> jax.Array:
    """Replicate ``value`` on ``reference``'s named-sharding mesh."""
    reference_mesh = resolve_array_mesh(reference)
    if reference_mesh is None:
        return value
    target = replicated_named_sharding(reference_mesh)
    current = getattr(value, "sharding", None)
    if isinstance(current, NamedSharding) and mesh_matches(current.mesh, reference_mesh) and current.spec == target.spec:
        return value
    return jax.device_put(value, target)


def final_stage_replicated_sharding(
    model: tp.Any,
    mesh: OptionalMesh,
    fallback_sharding: jax.sharding.Sharding,
) -> jax.sharding.Sharding:
    """Return replicated sharding on the model's final PP stage when ``mesh`` is MPMD."""
    if not is_mpmd_mesh(mesh):
        return fallback_sharding
    total_layers = int(getattr(model.config.get_text_config(), "num_hidden_layers", 1))
    if hasattr(model, "_layer_physical_stage_assignment"):
        stage = model._layer_physical_stage_assignment(total_layers - 1, total_layers)
    else:
        mpmd_dim = int(getattr(mesh, "mpmd_dim", 1))
        stage = (mpmd_dim - 1, mpmd_dim)
    stage_mesh = resolve_stage_mesh(mesh, stage=stage)
    return fallback_sharding if stage_mesh is None else replicated_named_sharding(stage_mesh)


def specs_to_named_sharding(tree: tp.Any, mesh: OptionalMesh = None) -> tp.Any:
    """Convert a PyTree of ``PartitionSpec``s into a PyTree of ``NamedSharding``s."""
    active_mesh = mesh or pxla.thread_resources.env.physical_mesh
    jax_mesh, _ = _resolve_named_sharding_mesh(active_mesh)
    return jax.tree_util.tree_map(lambda spec: NamedSharding(spec=spec, mesh=jax_mesh), tree)


__all__ = [
    "CANONICAL_MESH_AXIS_NAMES",
    "AxisPolicy",
    "LogicalAxisRules",
    "MeshLike",
    "OptionalMesh",
    "PipelineStageRankResolver",
    "RuntimeShardingResolver",
    "SingleTokenRowsQueries",
    "StageMesh",
    "StageRankResolver",
    "TensorLayout",
    "axis_index",
    "coerce_axis_policy",
    "coerce_partition_spec",
    "coerce_runtime_sharding_resolver",
    "decode_mode_specs",
    "final_stage_replicated_sharding",
    "inference_mode_forces_decode",
    "inference_mode_single_token_rows",
    "is_mpmd_mesh",
    "is_valid_mesh",
    "logical_axis_rules",
    "mesh_axis_size",
    "mesh_matches",
    "mesh_partition_product",
    "metadata_for_layout",
    "normalize_axis_names",
    "partition_spec_for_mesh",
    "pick_array_mesh",
    "pick_mesh",
    "record_single_token_rows_queries",
    "replicate_on_array_mesh",
    "replicated_named_sharding",
    "resolve_array_mesh",
    "resolve_safe_sharding",
    "resolve_stage_cache_mesh",
    "resolve_stage_mesh",
    "sanitize_partition_spec_for_shape",
    "sanitize_partition_specs_for_shape_tree",
    "sanitize_sharding_axes_for_shape",
    "sharding_for_layout",
    "single_token_rows",
    "specs_to_named_sharding",
]
