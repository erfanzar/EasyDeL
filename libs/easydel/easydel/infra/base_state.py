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

"""Immutable JAX PyTree state container (:class:`EasyDeLState`) for training and inference."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import datetime as dt
import inspect
import json
import os
import typing as tp
import uuid
from typing import Self

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
import spectrax as spx
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from jax import device_get
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import PartitionAxis, make_shard_and_gather_fns
from spectrax.serialization import AsyncCheckpointManager, Checkpointer

from easydel.infra.factory import TaskType
from easydel.utils.checkpoint_compat import legacy_checkpoint_key_aliases
from easydel.utils.helpers import is_remote_path
from easydel.utils.traversals import deepcopy_model

from .sharding import (
    MeshLike,
    replicated_named_sharding,
    sanitize_partition_spec_for_shape,
    sanitize_partition_specs_for_shape_tree,
)
from .utils import device_put_or_shard_abstract, materialize_meta_leaves


class _PyTreeNode:
    """Frozen dataclass base class registered as a keyed JAX PyTree."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        dataclasses.dataclass(cls, frozen=True)
        jax.tree_util.register_pytree_with_keys(cls, cls._tree_flatten_with_keys, cls._tree_unflatten)

    @classmethod
    def _tree_flatten_with_keys(cls, obj):
        children, aux = [], []
        for f in dataclasses.fields(obj):
            val = getattr(obj, f.name)
            is_node = f.metadata.get("pytree_node", True)
            if is_node:
                children.append((jax.tree_util.GetAttrKey(f.name), val))
                aux.append((f.name, None, is_node))
            else:
                aux.append((f.name, val, is_node))
        return children, tuple(aux)

    @classmethod
    def _tree_unflatten(cls, aux, children):
        kwargs = {}
        child_iter = iter(children)
        for name, val, is_node in aux:
            kwargs[name] = next(child_iter) if is_node else val
        return cls(**kwargs)

    def replace(self, **kwargs):
        """Return a copy of this node with selected fields replaced."""
        return dataclasses.replace(self, **kwargs)


def _field(pytree_node=True, default=dataclasses.MISSING, default_factory=dataclasses.MISSING, **kwargs):
    """Build a dataclass field tagged with ``pytree_node`` metadata."""
    metadata = {**kwargs.pop("metadata", {}), "pytree_node": pytree_node}
    if default_factory is not dataclasses.MISSING:
        return dataclasses.field(default_factory=default_factory, metadata=metadata, **kwargs)
    return dataclasses.field(default=default, metadata=metadata, **kwargs)


if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfigDict
    from easydel.infra.etils import EasyDeLBackends, EasyDeLPlatforms
    from easydel.layers import QuantizationConfig

    from .base_module import EasyDeLBaseModule

AM = AsyncCheckpointManager
WEIGHTS_NAME = "easydel-model.parameters"
OPTIMIZER_NAME = "easydel-optstate.parameters"
OPTIMIZER_STRUCT_NAME = "easydel-optstate.structure"
TX_STRUCT_JSON = "tx_structure.json"
RESUME_MODEL_SUBDIR = "_resume_model"

logger = get_logger(__name__)


def _is_sharding_leaf(value: tp.Any) -> bool:
    return isinstance(value, jax.sharding.Sharding) or value is None


def _optimizer_state_shardings_from_params(
    tx: optax.GradientTransformation | None,
    opt_state: tp.Any,
    param_shardings: tp.Any,
    replicated: jax.sharding.NamedSharding,
) -> tp.Any:
    """Mirror per-parameter ``NamedSharding``s onto matching optimizer state slots."""
    param_slot_shardings = jax.tree_util.tree_map(
        lambda v: v if isinstance(v, jax.sharding.NamedSharding) else replicated,
        param_shardings,
        is_leaf=_is_sharding_leaf,
    )

    def _sanitize_slot_shardings(slot_shardings: tp.Any) -> tp.Any:
        adjusted = 0

        def _sanitize(slot: tp.Any, sharding: tp.Any) -> tp.Any:
            nonlocal adjusted
            if not isinstance(sharding, jax.sharding.NamedSharding) or not hasattr(slot, "shape"):
                return sharding
            spec = getattr(sharding, "spec", None)
            if not isinstance(spec, PartitionSpec):
                return sharding
            safe_spec = sanitize_partition_spec_for_shape(spec=spec, shape=tuple(slot.shape), mesh=sharding.mesh)
            if safe_spec == spec:
                return sharding
            adjusted += 1
            return jax.sharding.NamedSharding(sharding.mesh, safe_spec, memory_kind=sharding.memory_kind)

        sanitized = jax.tree_util.tree_map(_sanitize, opt_state, slot_shardings, is_leaf=_is_sharding_leaf)
        if adjusted:
            logger.warning("Adjusted %d optimizer-state shardings to match slot shapes.", adjusted)
        return sanitized

    if tx is not None and hasattr(optax, "tree_map_params"):
        try:
            slot_shardings = optax.tree_map_params(
                tx,
                lambda _param, ns: ns if isinstance(ns, jax.sharding.NamedSharding) else replicated,
                opt_state,
                param_shardings,
                transform_non_params=lambda _: replicated,
                is_leaf=_is_sharding_leaf,
            )
            return _sanitize_slot_shardings(slot_shardings)
        except ValueError as exc:
            markers = (
                "Mismatch custom node data",
                "different pytree metadata",
                "pytree structure error",
                "Expected named tuple",
                "Dict key mismatch",
            )
            if not any(m in str(exc) for m in markers):
                raise

    param_path_shardings = {
        tuple(path): sharding
        for path, sharding in jax.tree_util.tree_flatten_with_path(param_slot_shardings, is_leaf=_is_sharding_leaf)[0]
    }
    suffix_lengths = sorted({len(p) for p in param_path_shardings}, reverse=True)

    def _sharding_by_path(path: tuple, leaf: tp.Any) -> jax.sharding.NamedSharding:
        path = tuple(path)
        for n in suffix_lengths:
            if len(path) >= n and (hit := param_path_shardings.get(path[-n:])) is not None:
                return hit
        own = getattr(leaf, "sharding", None)
        if isinstance(own, jax.sharding.NamedSharding) and own.mesh == replicated.mesh:
            return own
        return replicated

    return _sanitize_slot_shardings(jax.tree_util.tree_map_with_path(_sharding_by_path, opt_state))


def _materialize_replicated_setup_scalars(tree: tp.Any, shardings: tp.Any) -> tp.Any:
    """Place replicated scalar optimizer counters directly onto their target ``NamedSharding``."""

    def _place_scalar(leaf: tp.Any, sharding: tp.Any) -> tp.Any:
        if (
            not isinstance(leaf, jax.Array)
            or not isinstance(sharding, jax.sharding.NamedSharding)
            or tuple(getattr(leaf, "shape", ())) != ()
            or getattr(sharding, "spec", None) != PartitionSpec()
        ):
            return leaf
        source_sharding = getattr(leaf, "sharding", None)
        if isinstance(source_sharding, jax.sharding.NamedSharding) and source_sharding == sharding:
            return leaf
        return jax.device_put(device_get(leaf), sharding)

    return jax.tree_util.tree_map(_place_scalar, tree, shardings, is_leaf=_is_sharding_leaf)


def _place_optimizer_state(
    tx: optax.GradientTransformation | None,
    opt_state: tp.Any,
    param_shardings: tp.Any,
    replicated: jax.sharding.NamedSharding,
    *,
    label: str,
) -> tp.Any:
    """Mirror parameter shardings onto ``opt_state``, materialize scalars, and place leaves."""
    shardings = _optimizer_state_shardings_from_params(tx, opt_state, param_shardings, replicated)
    opt_state = _materialize_replicated_setup_scalars(opt_state, shardings)
    return spx.place_setup_tree_with_shardings(opt_state, shardings, label=label)


def _scalar_step_value(value: tp.Any) -> int:
    """Return a Python int from checkpoint/training-step scalar metadata."""
    arr = jnp.asarray(value)
    if arr.size > 1:
        arr = arr.reshape(-1)[0]
    return int(device_get(arr))


def _step_array_like(value: tp.Any, reference: tp.Any) -> jax.Array:
    """Materialize ``value`` with the dtype and sharding of ``reference``."""
    step = jnp.asarray(_scalar_step_value(value), dtype=getattr(reference, "dtype", jnp.int32))
    if isinstance(reference, jax.Array) and isinstance(
        (sh := getattr(reference, "sharding", None)), jax.sharding.Sharding
    ):
        return jax.device_put(device_get(step), sh)
    return step


def _read_checkpoint_metadata(load_directory: str | os.PathLike | ePathLike) -> dict[str, tp.Any]:
    """Best-effort read of ``metadata.json`` inside ``load_directory``."""
    metadata_path = ePath(load_directory) / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        metadata = json.loads(metadata_path.read_text())
    except Exception:
        logger.debug("Failed to read checkpoint metadata from %s.", metadata_path, exc_info=True)
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _has_saved_optimizer_state(load_directory: str | os.PathLike | ePathLike) -> bool:
    """Return whether ``load_directory`` contains resumable optimizer artifacts."""
    load_dir = ePath(load_directory)
    metadata = _read_checkpoint_metadata(load_dir)
    if "has_optimizer_state" in metadata:
        return bool(metadata["has_optimizer_state"])
    return any((load_dir / name).exists() for name in (TX_STRUCT_JSON, OPTIMIZER_STRUCT_NAME, "tx", OPTIMIZER_NAME))


def _has_resume_model(load_directory: str | os.PathLike | ePathLike) -> bool:
    """Return whether ``load_state`` should restore the model from ``_resume_model``."""
    load_dir = ePath(load_directory)
    metadata = _read_checkpoint_metadata(load_dir)
    if "has_resume_model" in metadata:
        return bool(metadata["has_resume_model"])
    return (load_dir / RESUME_MODEL_SUBDIR).exists() and _has_saved_optimizer_state(load_dir)


def _get_checkpoint_step(load_directory: str | os.PathLike | ePathLike) -> int | None:
    """Return the integer step from ``metadata.json`` when present and valid."""
    step = _read_checkpoint_metadata(load_directory).get("step")
    if step is None:
        return None
    try:
        return int(step)
    except (TypeError, ValueError):
        logger.debug("Ignoring non-integer checkpoint step %r from %s.", step, load_directory)
        return None


def _is_optimizer_template_incompatibility(exc: Exception) -> bool:
    """Return whether an optimizer restore exception indicates a key/shape template mismatch."""
    message = str(exc)
    return (isinstance(exc, KeyError) and "Missing array for key" in message) or (
        isinstance(exc, ValueError) and "Array shape mismatch for key" in message
    )


def _reconcile_optimizer_dtypes(opt_state: tp.Any, template: tp.Any) -> tuple[tp.Any, dict[str, int]]:
    """Cast restored floating optimizer leaves to match ``template`` dtypes, validating structure/shapes."""
    state_items, state_def = jax.tree_util.tree_flatten_with_path(opt_state)
    template_items, template_def = jax.tree_util.tree_flatten_with_path(template)
    if state_def != template_def:
        raise ValueError(
            f"Restored optimizer state structure does not match the live optimizer template: {state_def} vs {template_def}."
        )
    casts: dict[str, int] = {}
    leaves = []
    for (path, leaf), (_, want) in zip(state_items, template_items, strict=True):
        have_dtype, want_dtype = getattr(leaf, "dtype", None), getattr(want, "dtype", None)
        if have_dtype is None or want_dtype is None:
            leaves.append(leaf)
            continue
        name = jax.tree_util.keystr(path)
        if tuple(leaf.shape) != tuple(want.shape):
            raise ValueError(f"Optimizer leaf {name} has shape {tuple(leaf.shape)}, expected {tuple(want.shape)}.")
        if have_dtype != want_dtype:
            if not (jnp.issubdtype(have_dtype, jnp.floating) and jnp.issubdtype(want_dtype, jnp.floating)):
                raise ValueError(
                    f"Optimizer leaf {name} has dtype {have_dtype}, expected {want_dtype}; only floating -> floating "
                    "casts are reconciled."
                )
            leaf = leaf.astype(want_dtype)
            pair = f"{have_dtype}->{want_dtype}"
            casts[pair] = casts.get(pair, 0) + 1
        leaves.append(leaf)
    return jax.tree_util.tree_unflatten(state_def, leaves), casts


class EasyDeLState(_PyTreeNode):
    """Immutable PyTree container holding model graph/state, optimizer state, and training step.

    Attributes:
        step: Training step counter.
        graphdef: Static SpectraX graph definition.
        graphstate: Trainable parameter state pytree.
        graphother: Non-parameter state pytree (buffers, RNGs, etc.).
        tx: Static Optax gradient transformation, or ``None``.
        opt_state: Optimizer state pytree, or ``None``.
        apply_fn: Optional custom apply callable.
        esurge_cache_scope_key: Unique cache scope identifier for eSurge.
    """

    step: int | jax.Array = _field(pytree_node=True)
    graphdef: spx.GraphDef = _field(pytree_node=False)
    graphstate: spx.State = _field(pytree_node=True)
    graphother: spx.State = _field(pytree_node=True)
    tx: optax.GradientTransformation | None = _field(pytree_node=False)
    opt_state: optax.OptState | None = _field(pytree_node=True)
    apply_fn: tp.Callable | None = _field(pytree_node=False, default=None)
    esurge_cache_scope_key: str = _field(pytree_node=False, default_factory=lambda: f"state-{uuid.uuid4().hex}")

    def apply_gradients(self: Self, *, grads) -> Self:
        """Apply ``grads`` via ``self.tx`` and return a new state with incremented ``step``."""
        if self.opt_state is None:
            raise RuntimeError("Optimizer state is not initialized. Call `init_tx()` first.")
        if self.tx is None:
            raise RuntimeError("Optimizer (tx) is not set. Call `init_tx()` first.")
        updates, new_opt_state = self.tx.update(updates=grads, state=self.opt_state, params=self.graphstate)
        if hasattr(self.tx, "apply_updates_hook"):
            graphstate = self.tx.apply_updates_hook(self.graphstate, updates)
        else:
            graphstate = optax.apply_updates(self.graphstate, updates)
        return self.replace(step=self.step + 1, graphstate=graphstate, opt_state=new_opt_state)

    @classmethod
    def create(
        cls,
        *,
        step: int | None = None,
        graphdef: spx.GraphDef | None = None,
        graphstate: spx.State | None = None,
        graphother: spx.State | None = None,
        model: spx.Module | None = None,
        trainable_selector: spx.SelectorSugar | None = None,
        tx: optax.GradientTransformation | None = None,
        opt_state: optax.OptState | None = None,
        init_opt_state: bool = False,
    ) -> Self:
        """Create an :class:`EasyDeLState` from either ``model`` or ``(graphdef, graphstate, graphother)``."""
        graph_params_provided = graphdef is not None or graphstate is not None or graphother is not None
        if model is not None and graph_params_provided:
            raise ValueError(
                "Cannot provide both a model and graph-related parameters. "
                "Choose either model or (graphdef, graphstate)."
            )

        if model is not None:
            if hasattr(model, "split_module"):
                graphdef, graphstate, graphother = (
                    model.split_module()
                    if trainable_selector is None
                    else model.split_module(trainable_selector=trainable_selector)
                )
            else:
                graphdef, state = spx.export(model)
                selector = (
                    getattr(model, "trainable_selector", "parameters")
                    if trainable_selector is None
                    else trainable_selector
                )
                graphstate, graphother = spx.as_selector(selector).partition_state(model, state)
        else:
            if trainable_selector is not None:
                raise ValueError("`trainable_selector` can only be used when constructing state from `model`.")
            provided_count = sum(x is not None for x in (graphdef, graphstate, graphother))
            if provided_count == 0:
                raise ValueError(
                    "Either `model` or all graph components (`graphdef`, `graphstate`, `graphother`) must be provided."
                )
            if provided_count != 3:
                raise ValueError("Graph components must be provided together: (`graphdef`, `graphstate`, `graphother`).")

        if init_opt_state and opt_state is not None:
            raise ValueError("When passing `init_opt_state` as `True` you can't also provide `opt_state`")
        if init_opt_state and tx is None:
            raise ValueError("When passing `init_opt_state` as `True` you have to also provide `tx`.")

        defer_sharded_opt_init = bool(init_opt_state and model is not None)
        if init_opt_state and not defer_sharded_opt_init:
            opt_state = tx.init(graphstate)
        if graphother is not None:
            graphother = materialize_meta_leaves(graphother, seed=42)

        state = cls(
            step=0 if step is None else step,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            tx=tx,
            opt_state=opt_state,
        )
        return state.init_tx(tx) if defer_sharded_opt_init else state

    def _optimizer_partition_specs(self, opt_state: tp.Any, *, mesh: MeshLike | None = None) -> tp.Any:
        """Derive shape-sanitized ``PartitionSpec``s for ``opt_state`` from parameter shardings."""
        mesh = mesh or self.model._get_mesh(None)
        if self.tx is not None and hasattr(optax, "tree_map_params"):
            try:
                param_specs = jax.tree_util.tree_map(
                    lambda s: s.spec, self.model.resolve_sharding_for_tree(self.graphstate, mesh=mesh)
                )
                partition_specs = optax.tree_map_params(
                    self.tx,
                    lambda _param, spec: spec,
                    opt_state,
                    param_specs,
                    transform_non_params=lambda _: PartitionSpec(),
                )
            except Exception:
                partition_specs = spx.match_partition_rules(((".*", PartitionSpec()),), opt_state)
        else:
            partition_specs = spx.match_partition_rules(((".*", PartitionSpec()),), opt_state)

        partition_specs, adjusted = sanitize_partition_specs_for_shape_tree(
            partition_specs=partition_specs, shape_tree=opt_state, mesh=mesh
        )
        if adjusted:
            logger.warning("Adjusted %d non-divisible optimizer sharding specs.", adjusted)
        return partition_specs

    @staticmethod
    def _materialized_tree_partition_specs(tree: tp.Any) -> tp.Any:
        """Materialize meta leaves and map shape-bearing leaves to replicated ``PartitionSpec()``."""
        tree = materialize_meta_leaves(tree, seed=42)
        return jax.tree_util.tree_map(
            lambda leaf: PartitionSpec() if hasattr(leaf, "shape") else None, tree, is_leaf=lambda x: x is None
        )

    def init_tx(self: Self, tx: optax.GradientTransformation) -> Self:
        """Initialize and shard optimizer state for ``self.graphstate`` using ``tx``."""
        mesh = self.model._get_mesh(None)
        replicated = replicated_named_sharding(mesh)
        param_shardings = spx.extract_sharding_structure(self.graphstate, mesh=mesh)

        try:
            opt_state_struct = jax.eval_shape(tx.init, self.graphstate)
        except Exception:
            opt_state_struct = None

        if opt_state_struct is not None:
            out_shardings = _optimizer_state_shardings_from_params(tx, opt_state_struct, param_shardings, replicated)
            sharding_leaves = jax.tree_util.tree_leaves(out_shardings, is_leaf=_is_sharding_leaf)
            param_leaves = jax.tree_util.tree_leaves(param_shardings, is_leaf=_is_sharding_leaf)
            meshes = {
                s.mesh
                for s in (*sharding_leaves, *param_leaves)
                if isinstance(s, jax.sharding.NamedSharding) and isinstance(getattr(s, "mesh", None), jax.sharding.Mesh)
            }
            if (
                all(
                    isinstance(s, jax.sharding.NamedSharding) for s in (*sharding_leaves, *param_leaves) if s is not None
                )
                and len(meshes) == 1
                and all(
                    isinstance(leaf, (jax.ShapeDtypeStruct, jax.Array))
                    for leaf in jax.tree_util.tree_leaves(opt_state_struct)
                )
            ):
                with next(iter(meshes)):
                    opt_state = jax.jit(tx.init, out_shardings=out_shardings)(self.graphstate)
                opt_state = spx.place_setup_tree_with_shardings(opt_state, out_shardings, label="EasyDeLState.init_tx")
                return self.replace(tx=tx, opt_state=opt_state)

        opt_state = _place_optimizer_state(
            tx, tx.init(self.graphstate), param_shardings, replicated, label="EasyDeLState.init_tx"
        )
        return self.replace(tx=tx, opt_state=opt_state)

    def shard_optimizer_state(self, opt_state: tp.Any | None = None) -> Self:
        """Shard ``opt_state`` (or ``self.opt_state``) across the model mesh."""
        if opt_state is None:
            if self.opt_state is None:
                raise ValueError("Optimizer state is not initialized.")
            opt_state = self.opt_state
        mesh = self.model._get_mesh(None)
        if self.tx is not None:
            param_shardings = self.model.resolve_sharding_for_tree(self.graphstate, mesh=mesh)
            opt_state = _place_optimizer_state(
                self.tx,
                opt_state,
                param_shardings,
                replicated_named_sharding(mesh),
                label="EasyDeLState.shard_optimizer_state",
            )
        else:
            shard_fns, _ = make_shard_and_gather_fns(
                partition_specs=self._optimizer_partition_specs(opt_state, mesh=mesh), mesh=mesh
            )
            opt_state = jax.tree_util.tree_map(lambda f, o: f(o), shard_fns, opt_state)
        return self.replace(opt_state=opt_state)

    def gather_optimizer_state(self: Self) -> Self:
        """Gather ``self.opt_state`` from distributed devices."""
        if self.opt_state is None:
            raise RuntimeError("Optimizer state is not initialized.")
        mesh = self.model._get_mesh(None)
        _, gather = make_shard_and_gather_fns(
            partition_specs=self._optimizer_partition_specs(self.opt_state, mesh=mesh), mesh=mesh
        )
        return self.replace(opt_state=jax.tree_util.tree_map(lambda f, o: f(o), gather, self.opt_state))

    def merge(self: Self, tree) -> EasyDeLBaseModule:
        """Reconstruct the model module using ``tree`` and stop-gradient ``self.graphother``."""
        other = jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x, self.graphother)
        return tp.cast("EasyDeLBaseModule", spx.bind(self.graphdef, tree.merge(other, copy=False)))

    def merge_to_state(self: Self, tree) -> Self:
        """Return a new state with ``graphstate`` replaced by ``tree``."""
        return self.replace(graphstate=tree)

    @property
    def model(self) -> EasyDeLBaseModule:
        """Reconstruct and return the live :class:`EasyDeLBaseModule`."""
        model = spx.bind(self.graphdef, self.graphstate.merge(self.graphother, copy=False))
        object.__setattr__(model, "_esurge_cache_scope_key", self.esurge_cache_scope_key)
        return tp.cast("EasyDeLBaseModule", model)

    @property
    def size(self) -> int:
        """Total byte size of all JAX arrays in ``graphstate`` and ``opt_state``."""
        return sum(
            leaf.size * leaf.itemsize
            for tree in (self.opt_state, self.graphstate)
            if tree is not None
            for leaf in jax.tree_util.tree_leaves(tree)
            if isinstance(leaf, jnp.ndarray)
        )

    def load_optimizer(
        self: Self,
        load_directory: str | ePathLike,
        checkpointer: Checkpointer | None = None,
        tx_template: optax.GradientTransformation | None = None,
        checkpoint_load_chunk_size: int | None = None,
        checkpoint_load_concurrent_gb: int = 128,
        checkpoint_load_tensorstore_io_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_copy_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_cache_gb: int | None = 128,
        checkpoint_load_tensorstore_assume_metadata: bool = True,
        checkpoint_load_tensorstore_metadata_workers: int = 256,
        checkpoint_load_progress: bool | None = None,
        verbose: bool = True,
    ) -> Self:
        """Restore optimizer state and step from ``load_directory``."""
        load_directory = ePath(load_directory)
        if checkpointer is None:
            checkpointer = Checkpointer(base_path=str(load_directory), save_interval=None, step_policies=[])
        tx_template = tx_template if tx_template is not None else self.tx

        template = None
        if tx_template is not None:
            try:
                template = jax.eval_shape(tx_template.init, self.graphstate)
            except Exception:
                logger.warning(
                    "Failed to build an optimizer template for TensorStore restore; "
                    "retrying using the saved optimizer structure.",
                    exc_info=True,
                )

        try:
            opt_state, metadata = checkpointer.load_pytree(
                mesh=self.model.mesh,
                path=str(load_directory),
                prefix="tx",
                load_treedef=True,
                discover_latest=False,
                template=template,
                key_aliases=legacy_checkpoint_key_aliases,
                sharding_rules=self.model.resolve_shardings_regex(),
                chunk_size=checkpoint_load_chunk_size,
                concurrent_gb=checkpoint_load_concurrent_gb,
                tensorstore_io_concurrency=checkpoint_load_tensorstore_io_concurrency,
                tensorstore_copy_concurrency=checkpoint_load_tensorstore_copy_concurrency,
                tensorstore_cache_gb=checkpoint_load_tensorstore_cache_gb,
                tensorstore_assume_metadata=checkpoint_load_tensorstore_assume_metadata,
                tensorstore_metadata_workers=checkpoint_load_tensorstore_metadata_workers,
                show_progress=verbose if checkpoint_load_progress is None else checkpoint_load_progress,
            )
        except (KeyError, ValueError) as exc:
            if template is not None and _is_optimizer_template_incompatibility(exc):
                logger.error("Optimizer checkpoint is incompatible with the current optimizer template.", exc_info=True)
            raise

        from easydel.layers.layouts import (
            fused_layout_param_specs,
            read_fused_checkpoint_tp,
            retp_fused_optimizer_state,
        )
        from easydel.layers.layouts._canonical import validate_linear_attention_native_optimizer_layout
        from easydel.layers.layouts._runtime import tensor_parallel_size as _fused_layout_tp_size

        model = self.model
        saved_tp = read_fused_checkpoint_tp(load_directory)
        live_tp = _fused_layout_tp_size(getattr(model, "config", None))
        if saved_tp is None and (getattr(model, "fused_params", None) or fused_layout_param_specs(model)):
            saved_tp = 1
            if live_tp > 1:
                logger.warning(
                    "Legacy optimizer checkpoint without a recorded fused-param tp loaded under "
                    f"tp={live_tp}: assuming canonical tp=1 and re-interleaving fused optimizer "
                    "moments to match native weight loading. If this checkpoint was actually saved "
                    "under a different tensor-parallel size, stamp its real `fused_param_tp` into "
                    "the checkpoint's config.json (metadata only, no weight rewrite)."
                )
        validate_linear_attention_native_optimizer_layout(load_directory, model, opt_state)
        if saved_tp is not None:
            opt_state = retp_fused_optimizer_state(model, opt_state, saved_tp=saved_tp, target_tp=live_tp)
        if template is not None:
            opt_state, casts = _reconcile_optimizer_dtypes(opt_state, template)
            if casts:
                logger.info(
                    "Cast restored optimizer leaves to the live optimizer dtypes: "
                    + ", ".join(f"{count} x {pair}" for pair, count in sorted(casts.items()))
                )

        step = _read_checkpoint_metadata(load_directory).get("step")
        if step is None:
            step = metadata.get("step", 0)
        step_value = _scalar_step_value(step)
        step = (
            self.step
            if isinstance(self.step, jax.Array) and _scalar_step_value(self.step) == step_value
            else _step_array_like(step_value, self.step)
        )
        logger.info(f"Optimizer state loaded from {load_directory} (step {step_value}).")
        return self.replace(opt_state=opt_state, step=step)

    def save_optimizer(
        self,
        save_directory: str | ePathLike,
        float_dtype: jnp.dtype | None = None,
        checkpointer: Checkpointer | None = None,
        step: int | None = None,
    ) -> None:
        """Save ``self.opt_state`` under ``save_directory`` (prefix ``tx``)."""
        save_directory = ePath(save_directory)
        if checkpointer is None:
            checkpointer = Checkpointer(base_path=save_directory, save_interval=None, step_policies=[])
        if self.opt_state is None:
            logger.info("Current State don't contain any Optimizer.")
            return
        write_meta = not is_remote_path(save_directory) or jax.process_index() == 0
        if write_meta:
            save_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Coordinated optimizer save through {save_directory}")
        try:
            model = self.model
            with model.mesh:
                from easydel.layers.layouts import write_fused_layout_marker
                from easydel.layers.layouts._runtime import tensor_parallel_size as _fused_tp_size

                save_kwargs = {"extras": {"step": int(step)}} if step is not None else {}
                checkpointer.save_pytree(tree=self.opt_state, dtype=float_dtype, prefix="tx", **save_kwargs)
            if write_meta:
                write_fused_layout_marker(save_directory, _fused_tp_size(getattr(model, "config", None)))
        except Exception as e:
            logger.error(f"Optimizer save failed: {e!s}")
            raise

    def save_state(
        self,
        save_directory: str | os.PathLike | ePathLike,
        float_dtype: jnp.dtype | None = None,
        save_optimizer: bool = True,
        merge_lora_before_save: bool = False,
        step: int | None = None,
    ) -> None:
        """Save model weights, optional optimizer state, and discovery metadata to ``save_directory``."""
        save_directory = ePath(save_directory)
        if step is None:
            step = self.step.item() if isinstance(self.step, jnp.ndarray) else self.step
        should_save_merged_lora = merge_lora_before_save and getattr(self.model, "lora_is_enabled", False)
        has_resumable_optimizer = save_optimizer and getattr(self, "opt_state", None) is not None
        resume_model_to_save = self.model if should_save_merged_lora else None
        if save_optimizer:
            self.save_optimizer(save_directory=save_directory, float_dtype=float_dtype, step=step)
        else:
            logger.info("Skipping optimizer saving as requested.")

        def _save_model(model, directory):
            save_kwargs = (
                {"versioned": False} if "versioned" in inspect.signature(model.save_pretrained).parameters else {}
            )
            model.save_pretrained(save_directory=directory, float_dtype=float_dtype, step=step, **save_kwargs)

        if resume_model_to_save is not None:
            resume_directory = save_directory / RESUME_MODEL_SUBDIR
            logger.info(
                "Saving merged LoRA checkpoint to %s with a resume-safe LoRA copy in %s.",
                save_directory,
                resume_directory,
            )
            _save_model(resume_model_to_save, resume_directory)

        model_to_save = self.model
        if should_save_merged_lora:
            model_to_save = deepcopy_model(self.model)
            model_to_save.unwrap_lora_to_layers(verbose=False)
        _save_model(model_to_save, save_directory)

        try:
            if jax.process_index() == 0:
                metadata = {
                    "step": int(step),
                    "timestamp": dt.datetime.now(dt.UTC).isoformat(),
                    "is_temporary": False,
                    "has_optimizer_state": bool(has_resumable_optimizer),
                    "has_resume_model": bool(resume_model_to_save is not None),
                }
                (save_directory / "metadata.json").write_text(json.dumps(metadata))
        except Exception as exc:
            logger.warning(f"Failed to write checkpoint discovery metadata for {save_directory}: {exc}")

    @classmethod
    def load_state(
        cls,
        load_directory: str | os.PathLike,
        device: jax.Device | None = "cpu",  # type:ignore
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        sharding_axis_dims: collections.abc.Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        sharding_axis_names: collections.abc.Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        shard_fns: collections.abc.Mapping[tuple, tp.Callable] | dict | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        config_kwargs: EasyDeLBaseConfigDict | None = None,
        model_task: TaskType = TaskType.AUTO_BIND,
        auto_shard_model: bool = True,
        quantization_config: "QuantizationConfig | None" = None,
        apply_quantization: bool = False,
        verbose: bool = True,
        tx_template: optax.GradientTransformation | None = None,
        checkpoint_load_chunk_size: int | None = None,
        checkpoint_load_concurrent_gb: int = 128,
        checkpoint_load_tensorstore_io_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_copy_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_cache_gb: int | None = 128,
        checkpoint_load_tensorstore_assume_metadata: bool = True,
        checkpoint_load_tensorstore_metadata_workers: int = 256,
        checkpoint_load_progress: bool | None = None,
        skip_optimizer_state: bool = False,
        allow_optimizer_restore_failure: bool = True,
        trainable_selector: spx.SelectorSugar | None = None,
        **kwargs,
    ) -> Self:
        """Load an :class:`EasyDeLState` (model and optional optimizer state) from ``load_directory``."""
        from easydel.modules.auto.auto_configuration import AutoEasyDeLConfig

        from .base_module import EasyDeLBaseModule

        load_directory = ePath(load_directory)
        checkpoint_step = _get_checkpoint_step(load_directory)
        has_optimizer_state = _has_saved_optimizer_state(load_directory)
        if skip_optimizer_state and has_optimizer_state:
            logger.info("Checkpoint %s contains optimizer state; skipping optimizer restore by request.", load_directory)
            has_optimizer_state = False

        model_load_directory = load_directory
        resume_model_directory = load_directory / RESUME_MODEL_SUBDIR
        if resume_model_directory.exists() and _has_resume_model(load_directory):
            model_load_directory = resume_model_directory
        elif resume_model_directory.exists():
            logger.info(
                "Ignoring %s because checkpoint %s does not declare it as the state-load source; loading merged root model.",
                resume_model_directory,
                load_directory,
            )
        if not model_load_directory.exists():
            model_load_directory = load_directory

        ts_load_kwargs = dict(
            checkpoint_load_chunk_size=checkpoint_load_chunk_size,
            checkpoint_load_concurrent_gb=checkpoint_load_concurrent_gb,
            checkpoint_load_tensorstore_io_concurrency=checkpoint_load_tensorstore_io_concurrency,
            checkpoint_load_tensorstore_copy_concurrency=checkpoint_load_tensorstore_copy_concurrency,
            checkpoint_load_tensorstore_cache_gb=checkpoint_load_tensorstore_cache_gb,
            checkpoint_load_tensorstore_assume_metadata=checkpoint_load_tensorstore_assume_metadata,
            checkpoint_load_tensorstore_metadata_workers=checkpoint_load_tensorstore_metadata_workers,
            checkpoint_load_progress=checkpoint_load_progress,
        )
        config = AutoEasyDeLConfig.from_pretrained(
            model_load_directory,
            sharding_axis_dims=sharding_axis_dims,
            sharding_dcn_axis_dims=sharding_dcn_axis_dims,
            sharding_axis_names=sharding_axis_names,
            partition_axis=partition_axis,
            from_torch=False,
            backend=backend,
            platform=platform,
            model_task=model_task,
        )
        model_task = AutoEasyDeLConfig.bind_model_task(model_task, config.architectures)

        class _BaseModuleLoader(EasyDeLBaseModule):
            _model_task = model_task

        model = _BaseModuleLoader.from_pretrained(
            pretrained_model_name_or_path=model_load_directory,
            device=device,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            sharding_axis_dims=sharding_axis_dims,
            sharding_dcn_axis_dims=sharding_dcn_axis_dims,
            sharding_axis_names=sharding_axis_names,
            partition_axis=partition_axis,
            shard_fns=shard_fns,
            backend=backend,
            platform=platform,
            config_kwargs=config_kwargs,
            auto_shard_model=auto_shard_model,
            quantization_config=quantization_config,
            apply_quantization=apply_quantization,
            verbose=verbose,
            **ts_load_kwargs,
            **kwargs,
        )
        state = cls.create(
            step=jnp.asarray(0 if checkpoint_step is None else checkpoint_step, dtype=jnp.int32),
            model=model,
            trainable_selector=model.trainable_selector if trainable_selector is None else trainable_selector,
        )
        if has_optimizer_state:
            try:
                with jax.default_device(device) if device is not None else contextlib.nullcontext():
                    state = state.load_optimizer(
                        load_directory=load_directory, tx_template=tx_template, verbose=verbose, **ts_load_kwargs
                    )
            except Exception as exc:
                if not allow_optimizer_restore_failure:
                    raise
                logger.warning(
                    "EasyDeLState couldn't restore the optimizer/tx: %s: %s", type(exc).__name__, exc, exc_info=True
                )
        else:
            logger.info("Checkpoint %s does not contain optimizer state; skipping optimizer restore.", load_directory)
        return state.shard_state() if auto_shard_model else state

    def shard_with_shape(self: Self, shape) -> Self:
        """Apply sharding annotations from a matching ``shape`` pytree to all leaves."""
        return jax.tree_util.tree_map(
            lambda value, annotation: device_put_or_shard_abstract(value, getattr(annotation, "sharding", annotation)),
            self,
            shape,
        )

    def shard_state(self, mesh: MeshLike | None = None) -> Self:
        """Shard ``step``, ``graphstate``, ``graphother``, and ``opt_state`` across ``mesh``."""
        mesh = mesh or self.model._get_mesh(None)
        replicated = replicated_named_sharding(mesh)
        step = self.step if isinstance(self.step, jax.Array) else jnp.asarray(self.step, dtype=jnp.int32)
        graphstate = self.model.apply_sharding_for_tree(self.graphstate, mesh=mesh)
        graphother = self.model.apply_sharding_for_tree(self.graphother, mesh=mesh)
        opt_state = self.opt_state
        if opt_state is not None:
            param_shardings = spx.extract_sharding_structure(graphstate, mesh=mesh)
            opt_state = _place_optimizer_state(
                self.tx, opt_state, param_shardings, replicated, label="EasyDeLState.shard_state"
            )
        return self.replace(
            step=jax.device_put(step, replicated), graphstate=graphstate, graphother=graphother, opt_state=opt_state
        )

    def gather_state(self) -> Self:
        """Gather both optimizer state (if present) and model state from distributed devices."""
        if self.opt_state is not None:
            self = self.gather_optimizer_state()
        return self.gather_model()

    def gather_model(self, mesh: MeshLike | None = None) -> Self:
        """Gather ``graphstate`` and ``graphother`` from distributed devices."""
        mesh = mesh or self.model._get_mesh(None)
        graphstate = jax.tree_util.tree_map(device_get, self.graphstate)
        graphother = materialize_meta_leaves(self.graphother, seed=42)
        _, graphother_gather = make_shard_and_gather_fns(
            partition_specs=self._materialized_tree_partition_specs(graphother), mesh=mesh
        )
        graphother = jax.tree_util.tree_map(lambda f, o: f(o), graphother_gather, graphother)
        return self.replace(graphstate=graphstate, graphother=graphother)

    def shard_model(self: Self, mesh: MeshLike | None = None) -> Self:
        """Shard ``graphstate`` and ``graphother`` across ``mesh``."""
        graphstate = self.model.apply_sharding_for_tree(self.graphstate, mesh=mesh)
        graphother = self.model.apply_sharding_for_tree(materialize_meta_leaves(self.graphother, seed=42), mesh=mesh)
        return self.replace(graphstate=graphstate, graphother=graphother)

    @property
    def mesh(self) -> spx.SpxMesh:
        """Active device mesh from the underlying model."""
        return self.model.mesh

    @property
    def shardings(self) -> Self:
        """PyTree matching ``self`` with each array replaced by its ``.sharding`` (or ``None``)."""
        return jax.tree_util.tree_map(lambda x: x.sharding if hasattr(x, "sharding") else None, self)

    def __repr__(self) -> str:
        return ("TxIncluded-" if self.opt_state is not None else "") + "EasyDeLState-" + str(self.model)

    __str__ = __repr__
