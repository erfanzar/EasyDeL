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

"""Modular inference-mesh sharding and weight-transfer bridge for eSurge.

Decouples rollout/evaluation sharding (for example ``(1, -1, 1, 1, 4, 1)`` or
``(1, -1, 1, 1, 8, 1)`` for pure DP + TP inference) from the training mesh
(typically FSDP + TP such as ``(1, 1, -1, 1, 4, 1)``) without mutating the
training model, its ``config.mesh``, or its live parameter buffers.

Key guarantees:

* **Non-mutating config clone**: deep-copies ``model.config``, recursively
  updates ``sharding_axis_dims`` / ``sharding_dcn_axis_dims`` across nested
  sub-configs (including VLM text/vision configs), and clears cached
  ``_hidden_*mesh`` handles so ``infer_config.mesh`` resolves on the requested
  inference topology.
* **TP-portable fused-layout safety**: whenever ``tp_train != tp_infer``,
  de-interleaves fused TP-interleaved projections (QKV, gate-up, linear
  attention merged projections/conv1d, MoE expert gate-up, including quantized
  leaves) from ``tp_train`` and re-interleaves them to ``tp_infer`` inside the
  compiled transfer pass. When ``tp_train == tp_infer``, no layout permutation
  runs.
* **Non-donating compiled transfer**: training buffers are never donated or
  modified, and the compiled cross-mesh transfer function is cached per engine
  so subsequent RL weight refreshes reuse the compiled executable.
"""

from __future__ import annotations

import collections.abc
import copy
import math
import re
import typing as tp

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from easydel.infra.sharding import replicated_named_sharding, sanitize_partition_spec_for_shape
from easydel.layers.layouts._canonical import (
    _is_quantized_leaf,
    _matches_fused_leaf,
    _module_fused_specs,
    _transform_last_axis,
)
from easydel.layers.layouts._runtime import tensor_parallel_size

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig
    from easydel.infra.base_module import EasyDeLBaseModule

logger = get_logger(__name__)

DEFAULT_INFERENCE_SHARDING_AXIS_NAMES: tp.Final[tuple[str, ...]] = ("pp", "dp", "fsdp", "ep", "tp", "sp")
_HIDDEN_MESH_ATTRS: tp.Final[tuple[str, ...]] = ("_hidden_mesh", "_hidden_explicit_mesh", "_hidden_manual_mesh")


def normalize_sharding_axis_dims(
    value: tp.Any,
    *,
    axis_names: collections.abc.Sequence[str] = DEFAULT_INFERENCE_SHARDING_AXIS_NAMES,
    field_name: str = "sharding_axis_dims",
) -> tuple[int, ...] | None:
    """Normalize a sharding axis specification into a validated ``tuple[int, ...]``.

    Accepts ``None``, a comma- or whitespace-separated string (with optional
    surrounding parentheses or brackets, e.g. ``"1,-1,1,1,8,1"`` or
    ``"(1, -1, 1, 1, 8, 1)"``), a sequence of integers, or an axis-name mapping
    such as ``{"dp": -1, "tp": 8}``.

    Args:
        value: Raw sharding axis specification or ``None``.
        axis_names: Expected ordered mesh axis names. Defaults to EasyDeL's
            6-axis convention ``("pp", "dp", "fsdp", "ep", "tp", "sp")``.
        field_name: Field name used in error messages.

    Returns:
        Normalized ``tuple[int, ...]`` matching ``len(axis_names)``, or ``None``
        when ``value is None``.

    Raises:
        TypeError: If ``value`` has an unsupported type or non-integer entries.
        ValueError: If length, sign, zero entries, or multiple ``-1`` entries
            are invalid.
    """
    if value is None:
        return None

    expected_names = tuple(str(name) for name in axis_names)
    expected_len = len(expected_names)

    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("(") and stripped.endswith(")")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            stripped = stripped[1:-1].strip()
        if not stripped:
            raise ValueError(f"`{field_name}` must be non-empty when provided as a string.")
        raw_parts = [part for part in re.split(r"[,\s]+", stripped) if part]
        parsed: list[int] = []
        for part in raw_parts:
            try:
                parsed.append(int(part))
            except ValueError as exc:
                raise ValueError(f"`{field_name}` contains non-integer token {part!r} in {value!r}.") from exc
        dims = tuple(parsed)
    elif isinstance(value, collections.abc.Mapping):
        unknown = [str(k) for k in value if str(k) not in expected_names]
        if unknown:
            raise ValueError(
                f"`{field_name}` contains unknown mesh axis name(s) {unknown}; expected subset of {expected_names}."
            )
        parsed = []
        for name in expected_names:
            raw_dim = value.get(name, 1)
            if isinstance(raw_dim, bool) or not isinstance(raw_dim, (int, np.integer)):
                raise TypeError(f"`{field_name}[{name!r}]` must be an integer, got {type(raw_dim).__name__}.")
            parsed.append(int(raw_dim))
        dims = tuple(parsed)
    elif isinstance(value, collections.abc.Sequence) and not isinstance(value, (bytes, bytearray)):
        parsed = []
        for idx, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise TypeError(f"`{field_name}[{idx}]` must be an integer, got {type(item).__name__}.")
            parsed.append(int(item))
        dims = tuple(parsed)
    else:
        raise TypeError(
            f"`{field_name}` must be a sequence of ints, comma-separated string, mapping, or None; "
            f"got {type(value).__name__}."
        )

    if len(dims) != expected_len:
        raise ValueError(
            f"`{field_name}` must have {expected_len} entries for axes {expected_names}, got {len(dims)}: {dims}."
        )

    neg_one_count = 0
    for idx, dim in enumerate(dims):
        if dim == -1:
            neg_one_count += 1
        elif dim < 1:
            raise ValueError(f"`{field_name}[{idx}]` ({expected_names[idx]!r}) must be >= 1 or -1, got {dim}.")
    if neg_one_count > 1:
        raise ValueError(f"`{field_name}` may contain at most one -1 auto-fill entry, got {dims}.")

    return dims


def resolve_concrete_axis_dims(
    axis_dims: collections.abc.Sequence[int],
    total_devices: int,
    *,
    field_name: str = "sharding_axis_dims",
) -> tuple[int, ...]:
    """Resolve any ``-1`` entry in ``axis_dims`` against ``total_devices``.

    Mirrors :meth:`EasyDeLBaseConfig.create_mesh`: on single-device runtimes,
    multi-device specs collapse to all ``1``s; otherwise exact divisibility is
    enforced.

    Args:
        axis_dims: Normalized sequence of mesh axis sizes.
        total_devices: Total number of addressable+global devices in the runtime.
        field_name: Field name used in error messages.

    Returns:
        Concrete positive integer dimensions whose product equals ``total_devices``.

    Raises:
        ValueError: If ``total_devices`` is not positive or cannot be partitioned
            by ``axis_dims``.
    """
    dims = tuple(int(v) for v in axis_dims)
    total = int(total_devices)
    if total <= 0:
        raise ValueError(f"Cannot resolve `{field_name}` for non-positive device count {total}.")
    if total == 1:
        return tuple(1 for _ in dims)

    known_product = math.prod(d for d in dims if d != -1)
    if -1 in dims:
        if known_product <= 0 or total % known_product != 0:
            raise ValueError(
                f"`{field_name}={dims}` is incompatible with {total} device(s): "
                f"product of fixed axes ({known_product}) does not divide {total}."
            )
        inferred = total // known_product
        return tuple(inferred if d == -1 else d for d in dims)

    if known_product != total:
        raise ValueError(f"`{field_name}={dims}` has product {known_product}, which does not match {total} device(s).")
    return dims


def _iter_config_tree(root_config: tp.Any) -> list[tp.Any]:
    """Return ``root_config`` and every nested ``EasyDeLBaseConfig`` child."""
    from easydel.infra.base_module import EasyDeLBaseModule

    configs: list[tp.Any] = []
    visited: set[int] = set()
    pending = [root_config]
    while pending:
        cfg = pending.pop()
        if cfg is None or id(cfg) in visited:
            continue
        visited.add(id(cfg))
        configs.append(cfg)
        pending.extend(EasyDeLBaseModule._recursive_config_children(cfg))
    return configs


def clear_cached_meshes(config: tp.Any) -> None:
    """Clear cached ``_hidden_*mesh`` handles recursively across ``config`` and sub-configs.

    :meth:`EasyDeLBaseConfig.__deepcopy__` preserves cached JAX mesh references by
    design, so callers that clone a config with new ``sharding_axis_dims`` must
    invalidate those cached handles before touching ``config.mesh``.

    Args:
        config: Root :class:`EasyDeLBaseConfig` (may contain nested text/vision sub-configs).
    """
    for cfg in _iter_config_tree(config):
        for attr in _HIDDEN_MESH_ATTRS:
            if attr in getattr(cfg, "__dict__", {}) or hasattr(cfg, attr):
                try:
                    object.__setattr__(cfg, attr, None)
                except Exception:
                    pass


def _config_axis_names(config: tp.Any) -> tuple[str, ...]:
    """Return normalized mesh axis names from ``config``."""
    raw = getattr(config, "sharding_axis_names", None)
    if raw is None:
        return DEFAULT_INFERENCE_SHARDING_AXIS_NAMES
    if isinstance(raw, collections.abc.Mapping):
        return tuple(str(v) for v in raw.values())
    return tuple(str(v) for v in raw)


def _jax_mesh_of(mesh: tp.Any) -> Mesh | None:
    """Unwrap an :class:`spx.SpxMesh` or :class:`jax.sharding.Mesh` to a JAX ``Mesh``."""
    if mesh is None:
        return None
    inner = getattr(mesh, "jax_mesh", None)
    return inner if inner is not None else mesh


def _mesh_device_ids(mesh: tp.Any) -> tuple[int, ...] | None:
    """Return the flattened device-id sequence of ``mesh``, or ``None`` if unavailable."""
    jmesh = _jax_mesh_of(mesh)
    devices = getattr(jmesh, "devices", None)
    if devices is None:
        return None
    flat = np.asarray(devices).ravel()
    return tuple(int(getattr(dev, "id", idx)) for idx, dev in enumerate(flat))


def _mesh_total_devices(mesh: tp.Any) -> int:
    """Return the device count of ``mesh``, falling back to ``jax.device_count()``."""
    jmesh = _jax_mesh_of(mesh)
    devices = getattr(jmesh, "devices", None)
    if devices is not None:
        return int(np.asarray(devices).size)
    shape = getattr(mesh, "shape", None)
    if isinstance(shape, collections.abc.Mapping) and shape:
        return int(math.prod(int(v) for v in shape.values()))
    return int(jax.device_count())


def sharding_dims_match(
    model: EasyDeLBaseModule,
    sharding_axis_dims: collections.abc.Sequence[int] | None,
    sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
) -> bool:
    """Return ``True`` if ``model`` already runs on the requested sharding dims.

    Resolves ``-1`` entries against the live mesh device count so equivalent
    specs such as ``(1, 1, -1, 1, 4, 1)`` and ``(1, 1, 16, 1, 4, 1)`` on 64
    devices are recognized as identical and take the zero-overhead fast path.

    Args:
        model: Source EasyDeL model.
        sharding_axis_dims: Normalized requested inference axis dims, or ``None``.
        sharding_dcn_axis_dims: Optional normalized requested inference DCN axis dims.

    Returns:
        ``True`` when no inference resharding is required.
    """
    if sharding_axis_dims is None and sharding_dcn_axis_dims is None:
        return True

    config = getattr(model, "config", None)
    if config is None:
        return True

    axis_names = _config_axis_names(config)
    source_mesh = getattr(config, "_hidden_mesh", None) or getattr(config, "mesh", None)
    total_devices = _mesh_total_devices(source_mesh)

    if sharding_axis_dims is not None:
        target_dims = resolve_concrete_axis_dims(sharding_axis_dims, total_devices, field_name="sharding_axis_dims")
        source_shape = getattr(source_mesh, "shape", None)
        if isinstance(source_shape, collections.abc.Mapping) and all(name in source_shape for name in axis_names):
            source_dims = tuple(int(source_shape[name]) for name in axis_names)
        else:
            raw_source = normalize_sharding_axis_dims(
                getattr(config, "sharding_axis_dims", None),
                axis_names=axis_names,
                field_name="config.sharding_axis_dims",
            )
            if raw_source is None:
                return False
            source_dims = resolve_concrete_axis_dims(raw_source, total_devices, field_name="config.sharding_axis_dims")
        if source_dims != target_dims:
            return False

    if sharding_dcn_axis_dims is not None:
        raw_source_dcn = getattr(config, "sharding_dcn_axis_dims", None)
        source_dcn = (
            normalize_sharding_axis_dims(
                raw_source_dcn,
                axis_names=axis_names,
                field_name="config.sharding_dcn_axis_dims",
            )
            if raw_source_dcn is not None
            else None
        )
        if source_dcn != tuple(sharding_dcn_axis_dims):
            return False

    return True


def build_inference_config(
    source_config: EasyDeLBaseConfig,
    *,
    sharding_axis_dims: tuple[int, ...] | None,
    sharding_dcn_axis_dims: tuple[int, ...] | None = None,
    forced_mesh: spx.SpxMesh | None = None,
) -> EasyDeLBaseConfig:
    """Clone ``source_config`` onto a new inference mesh without mutating the source.

    Args:
        source_config: Training model configuration.
        sharding_axis_dims: Normalized target inference axis dims.
        sharding_dcn_axis_dims: Optional normalized target inference DCN axis dims.
        forced_mesh: Optional pre-built :class:`spx.SpxMesh` to bind instead of
            building a fresh mesh from ``create_mesh``.

    Returns:
        Deep-copied configuration with cleared cached meshes, updated recursive
        sharding attributes, and its fresh inference ``mesh`` bound.
    """
    from easydel.infra.base_module import EasyDeLBaseModule

    infer_config = copy.deepcopy(source_config)
    clear_cached_meshes(infer_config)

    updates: dict[str, tp.Any] = {}
    if sharding_axis_dims is not None:
        updates["sharding_axis_dims"] = tuple(int(v) for v in sharding_axis_dims)
    if sharding_dcn_axis_dims is not None:
        updates["sharding_dcn_axis_dims"] = tuple(int(v) for v in sharding_dcn_axis_dims)

    for key, val in updates.items():
        setattr(infer_config, key, val)
    if updates:
        EasyDeLBaseModule._apply_recursive_config_updates(infer_config, updates)

    # Clearing cached meshes again ensures any child created or touched above
    # starts clean before binding or creating the inference mesh.
    clear_cached_meshes(infer_config)
    if forced_mesh is not None:
        infer_config.set_model_mesh(forced_mesh)
    else:
        _ = infer_config.mesh
    return infer_config


def _normalize_leaf_key_str(path: tuple[tp.Any, ...]) -> str:
    """Convert a JAX pytree path (including ``spx.State`` slash-joined keys) to dotted form."""
    parts: list[str] = []
    for entry in path:
        if hasattr(entry, "key"):
            raw = str(entry.key)
        elif hasattr(entry, "name"):
            raw = str(entry.name)
        elif hasattr(entry, "idx"):
            raw = str(entry.idx)
        else:
            raw = str(entry)
        raw = raw.strip("/")
        if raw:
            parts.extend(seg for seg in raw.split("/") if seg)
    return ".".join(parts)


def _build_retp_plan(
    infer_template_model: EasyDeLBaseModule,
    graphstate: tp.Any,
    *,
    source_tp: int,
    target_tp: int,
) -> dict[int, tuple[tuple[int, ...], bool, str]]:
    """Map array-leaf indices in ``graphstate`` to fused TP re-interleave specs.

    Returns a dictionary ``array_index -> (segment_sizes, is_quantized, key_str)``
    covering every fused projection leaf that needs de-interleaving from
    ``source_tp`` and re-interleaving to ``target_tp``.
    """
    source_tp, target_tp = int(source_tp), int(target_tp)
    if source_tp == target_tp:
        return {}
    specs = _module_fused_specs(infer_template_model)
    if not specs:
        return {}

    plan: dict[int, tuple[tuple[int, ...], bool, str]] = {}
    array_idx = 0
    for path, leaf in jax.tree_util.tree_leaves_with_path(graphstate):
        if not isinstance(leaf, jax.Array):
            continue
        key_str = _normalize_leaf_key_str(path)
        for module_path, sizes in specs:
            if _matches_fused_leaf(key_str, module_path):
                plan[array_idx] = (tuple(int(s) for s in sizes), _is_quantized_leaf(key_str), key_str)
                break
        array_idx += 1
    return plan


def _split_arrays_and_non_arrays(tree: tp.Any) -> tuple[tp.Any, tuple[jax.Array, ...], list[tuple[int, tp.Any]]]:
    """Split a pytree into its treedef, flat ``jax.Array`` leaves, and non-array slots."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    arrays: list[jax.Array] = []
    non_arrays: list[tuple[int, tp.Any]] = []
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, jax.Array):
            arrays.append(leaf)
        else:
            non_arrays.append((idx, leaf))
    return treedef, tuple(arrays), non_arrays


def _rebuild_tree(
    treedef: tp.Any,
    arrays: tp.Sequence[jax.Array],
    non_arrays: tp.Sequence[tuple[int, tp.Any]],
) -> tp.Any:
    """Reassemble a pytree from transformed ``jax.Array`` leaves and preserved non-arrays."""
    total = len(arrays) + len(non_arrays)
    merged: list[tp.Any] = [None] * total
    non_array_map = dict(non_arrays)
    arr_iter = iter(arrays)
    for idx in range(total):
        if idx in non_array_map:
            merged[idx] = non_array_map[idx]
        else:
            merged[idx] = next(arr_iter)
    return jax.tree_util.tree_unflatten(treedef, merged)


def _resolve_sanitized_array_shardings(
    template_model: EasyDeLBaseModule,
    tree: tp.Any,
    infer_mesh: spx.SpxMesh,
) -> tuple[NamedSharding, ...]:
    """Resolve and shape-sanitize target ``NamedSharding``s for every ``jax.Array`` leaf in ``tree``."""
    infer_jax_mesh = _jax_mesh_of(infer_mesh)
    replicated = replicated_named_sharding(infer_mesh)
    raw_sharding_tree = template_model.resolve_sharding_for_tree(tree, mesh=infer_mesh)
    value_leaves = jax.tree_util.tree_leaves(tree)
    sharding_leaves = jax.tree_util.tree_leaves(raw_sharding_tree)

    out: list[NamedSharding] = []
    for leaf, raw_sharding in zip(value_leaves, sharding_leaves, strict=True):
        if not isinstance(leaf, jax.Array):
            continue
        if isinstance(raw_sharding, NamedSharding):
            spec = sanitize_partition_spec_for_shape(
                raw_sharding.spec, tuple(int(d) for d in leaf.shape), infer_jax_mesh
            )
            out.append(NamedSharding(infer_jax_mesh, spec if isinstance(spec, PartitionSpec) else PartitionSpec()))
        else:
            out.append(replicated)
    return tuple(out)


class InferenceShardingBridge:
    """Cached, non-mutating bridge from a training model's mesh to an inference mesh.

    Owned by a cached :class:`eSurge` engine created via
    ``model.get_esurge(sharding_axis_dims=...)``. Builds an abstract inference
    template module once, resolves and sanitizes target shardings on the
    inference mesh, and compiles/caches a non-donating weight transfer function
    that handles both cross-mesh resharding and fused-projection TP conversion.

    Attributes:
        sharding_axis_dims: Normalized target inference axis dims.
        sharding_dcn_axis_dims: Optional normalized target inference DCN axis dims.
        source_tp_size: Tensor-parallel size of the source (training) mesh.
        target_tp_size: Tensor-parallel size of the inference mesh.
        infer_config: Deep-copied inference config bound to ``infer_mesh``.
        infer_mesh: Target :class:`spx.SpxMesh` for inference.
        infer_graphdef: eSurge-compatible :class:`spx.GraphDef` on ``infer_mesh``.
    """

    def __init__(
        self,
        source_model: EasyDeLBaseModule,
        *,
        sharding_axis_dims: tuple[int, ...] | None,
        sharding_dcn_axis_dims: tuple[int, ...] | None = None,
        decoding_engine: str | None = None,
    ) -> None:
        """Initialize the bridge from ``source_model`` without touching its weights or config.

        Args:
            source_model: Live source EasyDeL model (typically on the training mesh).
            sharding_axis_dims: Normalized inference axis dims.
            sharding_dcn_axis_dims: Optional normalized inference DCN axis dims.
            decoding_engine: Optional explicit eSurge decoding engine selection.

        Raises:
            ValueError: If target dims are incompatible with available devices or
                alter parameter pytree structure relative to ``source_model``.
        """
        source_config = source_model.config
        axis_names = _config_axis_names(source_config)
        self.sharding_axis_dims = (
            normalize_sharding_axis_dims(sharding_axis_dims, axis_names=axis_names, field_name="sharding_axis_dims")
            if sharding_axis_dims is not None
            else None
        )
        self.sharding_dcn_axis_dims = (
            normalize_sharding_axis_dims(
                sharding_dcn_axis_dims,
                axis_names=axis_names,
                field_name="sharding_dcn_axis_dims",
            )
            if sharding_dcn_axis_dims is not None
            else None
        )
        self.decoding_engine = decoding_engine

        source_mesh = getattr(source_config, "_hidden_mesh", None) or getattr(source_config, "mesh", None)
        total_devices = _mesh_total_devices(source_mesh)
        if self.sharding_axis_dims is not None:
            self._concrete_target_dims = resolve_concrete_axis_dims(
                self.sharding_axis_dims,
                total_devices,
                field_name="sharding_axis_dims",
            )
        else:
            raw_src = normalize_sharding_axis_dims(
                getattr(source_config, "sharding_axis_dims", None),
                axis_names=axis_names,
                field_name="config.sharding_axis_dims",
            )
            self._concrete_target_dims = resolve_concrete_axis_dims(
                raw_src or (1, 1, -1, 1, 1, 1),
                total_devices,
                field_name="config.sharding_axis_dims",
            )

        self.source_mesh = source_mesh
        self.source_tp_size = int(tensor_parallel_size(source_config))
        self.infer_config = build_inference_config(
            source_config,
            sharding_axis_dims=self.sharding_axis_dims,
            sharding_dcn_axis_dims=self.sharding_dcn_axis_dims,
        )
        self.infer_mesh = self.infer_config.mesh
        self.target_tp_size = int(tensor_parallel_size(self.infer_config))

        if bool(getattr(self.infer_mesh, "is_mpmd", False)) and not bool(getattr(source_mesh, "is_mpmd", False)):
            raise ValueError(
                f"Inference sharding {self.sharding_axis_dims} enables MPMD pipeline parallelism (pp > 1) "
                "from an SPMD training model, which is not supported by InferenceShardingBridge. "
                "Keep pp=1 in `esurge_sharding_axis_dims` (e.g. `(1, -1, 1, 1, 8, 1)`)."
            )

        self._rebuild_template(source_model)
        self._same_device_order = self._check_same_device_order(source_mesh, self.infer_mesh)

        # Cached compiled transfer state (populated lazily on first weight transfer).
        self._transfer_cache_key: tuple[tp.Any, ...] | None = None
        self._compiled_fused_transfer: tp.Callable | None = None
        self._compiled_retp_only: tp.Callable | None = None
        self._cached_gs_shardings: tuple[NamedSharding, ...] | None = None
        self._cached_go_shardings: tuple[NamedSharding, ...] | None = None
        self._retp_plan: dict[int, tuple[tuple[int, ...], bool, str]] = {}

    @staticmethod
    def _check_same_device_order(left_mesh: tp.Any, right_mesh: tp.Any) -> bool:
        """Return ``True`` when two meshes cover the exact same ordered device list."""
        left_ids = _mesh_device_ids(left_mesh)
        right_ids = _mesh_device_ids(right_mesh)
        return left_ids is not None and right_ids is not None and left_ids == right_ids

    def _rebuild_template(self, source_model: EasyDeLBaseModule) -> None:
        """Construct the abstract inference template model and eSurge-compatible graphdef."""
        rebuilt = source_model._lazy_init_rebuilt_module(self.infer_config)
        compatible, update_kwargs = rebuilt._esurge_target_attention(self.decoding_engine)
        if not compatible:
            compat_cfg = copy.deepcopy(self.infer_config)
            for k, v in update_kwargs.items():
                setattr(compat_cfg, k, v)
            compat_cfg.set_model_mesh(self.infer_mesh)
            rebuilt = source_model._lazy_init_rebuilt_module(compat_cfg)
        self.infer_template_model = rebuilt
        self.infer_graphdef = rebuilt.graphdef

    def _rebuild_with_source_device_order(self, source_model: EasyDeLBaseModule) -> None:
        """Rebuild ``infer_mesh`` preserving ``source_mesh``'s physical device ordering.

        Used as an automatic fallback when multi-controller JAX rejects cross-order
        ``jax.device_put`` between two permuted meshes over the same device set.
        """
        src_jmesh = _jax_mesh_of(self.source_mesh)
        if src_jmesh is None or getattr(src_jmesh, "devices", None) is None:
            raise RuntimeError(
                "Cannot rebuild inference mesh preserving source device order: source mesh has no devices."
            )
        axis_names = _config_axis_names(self.infer_config)
        reshaped_devices = np.asarray(src_jmesh.devices).reshape(self._concrete_target_dims)
        aligned_jmesh = Mesh(reshaped_devices, axis_names)
        aligned_spx_mesh = spx.SpxMesh(jax_mesh=aligned_jmesh, mpmd_axis=None)
        self.infer_config = build_inference_config(
            source_model.config,
            sharding_axis_dims=self.sharding_axis_dims,
            sharding_dcn_axis_dims=self.sharding_dcn_axis_dims,
            forced_mesh=aligned_spx_mesh,
        )
        self.infer_mesh = self.infer_config.mesh
        self.target_tp_size = int(tensor_parallel_size(self.infer_config))
        self._rebuild_template(source_model)
        self._same_device_order = True
        self._transfer_cache_key = None
        self._compiled_fused_transfer = None
        self._compiled_retp_only = None
        self._cached_gs_shardings = None
        self._cached_go_shardings = None

    def _validate_structure(self, source_graphstate: tp.Any) -> None:
        """Verify source and inference template parameter structures match."""
        tmpl_gs = getattr(self.infer_template_model, "graphstate", None)
        if tmpl_gs is None:
            return
        src_struct = jax.tree_util.tree_structure(source_graphstate, is_leaf=lambda x: x is None)
        tgt_struct = jax.tree_util.tree_structure(tmpl_gs, is_leaf=lambda x: x is None)
        if src_struct != tgt_struct:
            raise ValueError(
                "Inference sharding changed the model's parameter tree structure "
                f"(source tp={self.source_tp_size} -> target tp={self.target_tp_size}, "
                f"sharding_axis_dims={self.sharding_axis_dims}). "
                "This typically happens when target TP does not divide linear-attention head counts "
                "and triggers a merged-vs-split projection fallback. Choose a target TP that divides "
                "the model's projection head counts."
            )

    def _apply_retp_arrays(self, gs_arrays: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """Pure-JAX fused-layout ``source_tp -> target_tp`` conversion over flat ``gs_arrays``."""
        if not self._retp_plan or self.source_tp_size == self.target_tp_size:
            return gs_arrays
        out = list(gs_arrays)
        for idx, (segments, is_quant, key_str) in self._retp_plan.items():
            arr = out[idx]
            if self.source_tp_size > 1:
                arr = _transform_last_axis(
                    arr,
                    segments,
                    self.source_tp_size,
                    to_canonical=True,
                    allow_packed_stride=is_quant,
                    leaf_name=key_str,
                )
            if self.target_tp_size > 1:
                arr = _transform_last_axis(
                    arr,
                    segments,
                    self.target_tp_size,
                    to_canonical=False,
                    allow_packed_stride=is_quant,
                    leaf_name=key_str,
                )
            out[idx] = arr
        return tuple(out)

    def _ensure_transfer_plan(
        self,
        graphstate: tp.Any,
        graphother: tp.Any,
        gs_treedef: tp.Any,
        go_treedef: tp.Any,
        gs_arrays: tuple[jax.Array, ...],
        go_arrays: tuple[jax.Array, ...],
    ) -> None:
        """Build or reuse cached target shardings, retp plan, and compiled transfer callables."""
        sig = (
            gs_treedef,
            go_treedef,
            tuple((tuple(a.shape), str(a.dtype)) for a in gs_arrays),
            tuple((tuple(a.shape), str(a.dtype)) for a in go_arrays),
            self._same_device_order,
        )
        if self._transfer_cache_key == sig:
            return

        self._validate_structure(graphstate)
        self._retp_plan = _build_retp_plan(
            self.infer_template_model,
            graphstate,
            source_tp=self.source_tp_size,
            target_tp=self.target_tp_size,
        )
        gs_out_shardings = _resolve_sanitized_array_shardings(self.infer_template_model, graphstate, self.infer_mesh)
        go_out_shardings = _resolve_sanitized_array_shardings(self.infer_template_model, graphother, self.infer_mesh)
        self._cached_gs_shardings = gs_out_shardings
        self._cached_go_shardings = go_out_shardings

        if self._same_device_order:

            def _fused_fn(gs_in: tuple[jax.Array, ...], go_in: tuple[jax.Array, ...]):
                return self._apply_retp_arrays(gs_in), go_in

            self._compiled_fused_transfer = jax.jit(
                _fused_fn,
                out_shardings=(gs_out_shardings, go_out_shardings),
            )
            self._compiled_retp_only = None
        else:
            self._compiled_fused_transfer = None
            if self._retp_plan and self.source_tp_size != self.target_tp_size:
                src_gs_shardings = tuple(getattr(a, "sharding", None) for a in gs_arrays)
                if all(s is not None for s in src_gs_shardings):
                    self._compiled_retp_only = jax.jit(
                        self._apply_retp_arrays,
                        out_shardings=src_gs_shardings,
                    )
                else:
                    self._compiled_retp_only = jax.jit(self._apply_retp_arrays)
            else:
                self._compiled_retp_only = None

        self._transfer_cache_key = sig

    def transfer_components(
        self,
        source_model: EasyDeLBaseModule,
    ) -> tuple[tp.Any, tp.Any, tp.Any]:
        """Transfer ``source_model`` weights onto ``self.infer_mesh`` without mutating ``source_model``.

        Args:
            source_model: Live EasyDeL model carrying up-to-date weights.

        Returns:
            ``(infer_graphdef, infer_graphstate, infer_graphother)`` sharded on
            ``self.infer_mesh`` and TP-interleaved for ``self.target_tp_size``.
        """
        _, graphstate, graphother = source_model.split_module()
        gs_treedef, gs_arrays, gs_non_arrays = _split_arrays_and_non_arrays(graphstate)
        go_treedef, go_arrays, go_non_arrays = _split_arrays_and_non_arrays(graphother)

        self._ensure_transfer_plan(graphstate, graphother, gs_treedef, go_treedef, gs_arrays, go_arrays)

        if self._same_device_order and self._compiled_fused_transfer is not None:
            new_gs_arrays, new_go_arrays = self._compiled_fused_transfer(gs_arrays, go_arrays)
        else:
            prepared_gs = self._compiled_retp_only(gs_arrays) if self._compiled_retp_only is not None else gs_arrays
            assert self._cached_gs_shardings is not None and self._cached_go_shardings is not None
            try:
                new_gs_arrays = tuple(
                    jax.device_put(arr, sharding)
                    for arr, sharding in zip(prepared_gs, self._cached_gs_shardings, strict=True)
                )
                new_go_arrays = tuple(
                    jax.device_put(arr, sharding)
                    for arr, sharding in zip(go_arrays, self._cached_go_shardings, strict=True)
                )
            except ValueError as exc:
                if "incompatible devices" not in str(exc).lower() and "device" not in str(exc).lower():
                    raise
                logger.warning(
                    "Cross-order device_put from training mesh to inference mesh failed (%s); "
                    "rebuilding inference mesh aligned with source device order.",
                    exc,
                )
                self._rebuild_with_source_device_order(source_model)
                self._ensure_transfer_plan(graphstate, graphother, gs_treedef, go_treedef, gs_arrays, go_arrays)
                assert self._compiled_fused_transfer is not None
                new_gs_arrays, new_go_arrays = self._compiled_fused_transfer(gs_arrays, go_arrays)

        new_graphstate = _rebuild_tree(gs_treedef, new_gs_arrays, gs_non_arrays)
        new_graphother = _rebuild_tree(go_treedef, new_go_arrays, go_non_arrays)
        return self.infer_graphdef, new_graphstate, new_graphother

    def build_inference_model(self, source_model: EasyDeLBaseModule) -> EasyDeLBaseModule:
        """Build a bound eSurge-compatible model on ``self.infer_mesh`` from ``source_model``.

        Args:
            source_model: Live EasyDeL model (left completely untouched).

        Returns:
            New :class:`EasyDeLBaseModule` bound to ``self.infer_graphdef`` with
            weights transferred onto ``self.infer_mesh``.
        """
        infer_graphdef, infer_graphstate, infer_graphother = self.transfer_components(source_model)
        infer_model = source_model.merge_module(infer_graphdef, infer_graphstate, infer_graphother)
        # Keep the model's cache scope aligned so any helper querying it sees the same lineage.
        scope = getattr(source_model, "_esurge_cache_scope_key", None)
        if scope is not None:
            try:
                object.__setattr__(infer_model, "_esurge_cache_scope_key", scope)
            except Exception:
                pass
        return infer_model


__all__ = (
    "DEFAULT_INFERENCE_SHARDING_AXIS_NAMES",
    "InferenceShardingBridge",
    "build_inference_config",
    "clear_cached_meshes",
    "normalize_sharding_axis_dims",
    "resolve_concrete_axis_dims",
    "sharding_dims_match",
)
