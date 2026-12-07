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

"""Identity-keyed WeakRef runtime cache and context resolver for operations.

Provides a zero-mutation, O(1) lookup layer over :class:`OperationRegistry` and
:class:`OperationMetadata` so any EasyDeL module, layer, or config can resolve
registered compute operations (stateless or cache-bearing) in one line:

* **Zero ``config.__dict__`` mutation** — cached metadata and operation
  instances never touch ``config.__dict__``, leaving ``hash_fn(config)``,
  ``PretrainedConfig.__eq__``, and JAX/SpectraX JIT cache keys completely
  untouched. On :class:`EasyDeLBaseConfig` instances, the cache bucket is
  anchored to a C-level slot outside ``__dict__`` and tracked weakly in
  ``_OP_CACHE`` with :func:`weakref.finalize` cleanup so garbage-collected
  configs (even though ``OperationMetadata.base_config`` references ``config``)
  are reclaimed immediately with zero memory leak.
* **Mesh-context awareness** — cache keys incorporate active config and ambient
  mesh identities (validated via weakrefs to guard against ``id()`` reuse) so
  ``with mesh:`` scopes and ``config.set_model_mesh(...)`` never serve stale
  mesh bindings.
* **ContextVar config propagation** — :func:`active_operation_config` binds a
  parent module's config for child :class:`spectrax.Module` layers that do not
  carry a direct ``config`` reference, with zero XLA runtime overhead.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import types
import typing as tp
import weakref
from contextvars import ContextVar

import jax
import spectrax as spx
from jax import numpy as jnp

from ._base_operation import BaseOperation, OperationRegistry
from ._operation_meta import OperationMetadata

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig
    from easydel.infra.sharding import MeshLike

__all__ = (
    "active_operation_config",
    "invalidate_operation_cache",
    "resolve_operation",
    "resolve_operation_metadata",
)

_ACTIVE_OP_CONFIG: ContextVar[EasyDeLBaseConfig | None] = ContextVar(
    "easydel_active_operation_config",
    default=None,
)

_MAX_DEFAULT_CACHE_SIZE: tp.Final[int] = 128
_CACHE_SLOT_NAME: tp.Final[str] = "_runtime_op_cache"
_CACHE_LOCK = threading.RLock()
_DEFAULT_REGISTRY_CREATE = OperationRegistry.create.__func__


def _is_none(value: tp.Any) -> bool:
    return value is None


def _has_cache_slot(obj: tp.Any) -> bool:
    """Return True when ``obj`` exposes the C-level ``_runtime_op_cache`` slot."""
    return isinstance(getattr(type(obj), _CACHE_SLOT_NAME, None), types.MemberDescriptorType)


def _make_mesh_matcher(mesh: tp.Any) -> tp.Callable[[tp.Any], bool]:
    """Return an identity predicate for ``mesh`` without leaking strong references."""
    if mesh is None:
        return _is_none
    try:
        ref = weakref.ref(mesh)
    except TypeError:
        return lambda other, _mesh=mesh: other is _mesh
    return lambda other, _ref=ref: _ref() is other


@dataclasses.dataclass(slots=True)
class _CachedMetadata:
    metadata: OperationMetadata | None
    metadata_ref: weakref.ReferenceType[OperationMetadata] | None
    config_mesh_match: tp.Callable[[tp.Any], bool]
    ambient_mesh_match: tp.Callable[[tp.Any], bool]

    def get(self) -> OperationMetadata | None:
        if self.metadata_ref is not None:
            return self.metadata_ref()
        return self.metadata


@dataclasses.dataclass(slots=True)
class _CachedOperation:
    operation: BaseOperation | None
    operation_ref: weakref.ReferenceType[BaseOperation] | None
    config_mesh_match: tp.Callable[[tp.Any], bool]
    ambient_mesh_match: tp.Callable[[tp.Any], bool]

    def get(self) -> BaseOperation | None:
        if self.operation_ref is not None:
            return self.operation_ref()
        return self.operation


@dataclasses.dataclass
class _ConfigCacheBucket:
    """Weakrefable per-config cache tables for metadata and operation instances."""

    metadata_cache: dict[tuple[tp.Any, ...], _CachedMetadata]
    op_cache: dict[tuple[tp.Any, ...], _CachedOperation]
    weak_values: bool = False


def _make_cached_metadata(
    metadata: OperationMetadata,
    *,
    config_mesh_match: tp.Callable[[tp.Any], bool],
    ambient_mesh_match: tp.Callable[[tp.Any], bool],
    weak: bool = False,
) -> _CachedMetadata | None:
    if weak:
        try:
            ref = weakref.ref(metadata)
        except TypeError:
            return None
        return _CachedMetadata(
            metadata=None,
            metadata_ref=ref,
            config_mesh_match=config_mesh_match,
            ambient_mesh_match=ambient_mesh_match,
        )
    return _CachedMetadata(
        metadata=metadata,
        metadata_ref=None,
        config_mesh_match=config_mesh_match,
        ambient_mesh_match=ambient_mesh_match,
    )


def _make_cached_operation(
    operation: BaseOperation,
    *,
    config_mesh_match: tp.Callable[[tp.Any], bool],
    ambient_mesh_match: tp.Callable[[tp.Any], bool],
    weak: bool = False,
) -> _CachedOperation | None:
    if weak:
        try:
            ref = weakref.ref(operation)
        except TypeError:
            return None
        return _CachedOperation(
            operation=None,
            operation_ref=ref,
            config_mesh_match=config_mesh_match,
            ambient_mesh_match=ambient_mesh_match,
        )
    return _CachedOperation(
        operation=operation,
        operation_ref=None,
        config_mesh_match=config_mesh_match,
        ambient_mesh_match=ambient_mesh_match,
    )


def _put_bucket_entry(
    cache: dict[tuple[tp.Any, ...], tp.Any],
    key: tuple[tp.Any, ...],
    entry: tp.Any,
    *,
    weak: bool,
) -> None:
    if weak and len(cache) >= _MAX_DEFAULT_CACHE_SIZE:
        with _CACHE_LOCK:
            dead_keys = [k for k, v in cache.items() if v.get() is None]
            for k in dead_keys:
                cache.pop(k, None)
    cache[key] = entry


@dataclasses.dataclass(slots=True)
class _ConfigCacheEntry:
    config_ref: weakref.ReferenceType[tp.Any]
    token: object
    finalizer: weakref.finalize
    bucket_ref: weakref.ReferenceType[_ConfigCacheBucket] | None
    strong_bucket: _ConfigCacheBucket | None

    def get_bucket(self) -> _ConfigCacheBucket | None:
        if self.bucket_ref is not None:
            return self.bucket_ref()
        return self.strong_bucket


_OP_CACHE: dict[int, _ConfigCacheEntry] = {}
_DEFAULT_METADATA_CACHE: dict[tuple[tp.Any, ...], _CachedMetadata] = {}
_DEFAULT_OP_CACHE: dict[tuple[tp.Any, ...], _CachedOperation] = {}


def _normalize_dtype_key(dtype: tp.Any) -> tp.Any:
    """Normalize JAX/NumPy/string dtypes into a canonical hashable cache key."""
    if dtype is None:
        return None
    try:
        return jnp.dtype(dtype)
    except TypeError:
        return dtype


def _get_ambient_mesh() -> MeshLike | None:
    """Return the active ambient SpectraX/JAX mesh, or ``None`` if unset/empty."""
    mesh: MeshLike | None = spx.get_incontext_mesh(raise_error=False)
    if mesh is None:
        phys = jax.interpreters.pxla.thread_resources.env.physical_mesh
        if phys is not None and not getattr(phys, "empty", False):
            mesh = phys
    if mesh is not None and getattr(mesh, "empty", False):
        return None
    return mesh


def _peek_config_mesh(config: tp.Any) -> MeshLike | None:
    """Read an already-bound mesh from ``config`` without triggering lazy mesh creation."""
    if config is None:
        return None
    if isinstance(getattr(type(config), "mesh", None), property):
        mesh = config.__dict__.get("_hidden_mesh") if hasattr(config, "__dict__") else None
    else:
        mesh = getattr(config, "mesh", None)
    if mesh is not None and not getattr(mesh, "empty", False):
        return mesh
    return None


def _resolve_mesh_context(
    config: tp.Any,
) -> tuple[MeshLike | None, MeshLike | None, tuple[int | None, int | None]]:
    """Capture active config and ambient meshes plus their identity key tuple."""
    config_mesh = _peek_config_mesh(config)
    ambient_mesh = _get_ambient_mesh()
    if config_mesh is not None and ambient_mesh is not None:
        if ambient_mesh is config_mesh or (
            getattr(ambient_mesh, "jax_mesh", ambient_mesh) is getattr(config_mesh, "jax_mesh", config_mesh)
        ):
            ambient_mesh = None
    mesh_key = (
        id(config_mesh) if config_mesh is not None else None,
        id(ambient_mesh) if ambient_mesh is not None else None,
    )
    return config_mesh, ambient_mesh, mesh_key


def _evict_config_entry(config_id: int, token: object) -> None:
    """Finalizer callback that removes a config's cache entry if still matching ``token``."""
    with _CACHE_LOCK:
        current = _OP_CACHE.get(config_id)
        if current is not None and current.token is token:
            _OP_CACHE.pop(config_id, None)


def _get_or_create_config_bucket(config: tp.Any) -> _ConfigCacheBucket | None:
    """Return the per-config cache bucket without mutating ``config.__dict__``."""
    config_id = id(config)
    entry = _OP_CACHE.get(config_id)
    if entry is not None and entry.config_ref() is config:
        bucket = entry.get_bucket()
        if bucket is not None:
            return bucket

    with _CACHE_LOCK:
        entry = _OP_CACHE.get(config_id)
        if entry is not None and entry.config_ref() is config:
            bucket = entry.get_bucket()
            if bucket is not None:
                return bucket
        try:
            config_ref = weakref.ref(config)
            token = object()
            finalizer = weakref.finalize(config, _evict_config_entry, config_id, token)
        except TypeError:
            return None
        if entry is not None:
            entry.finalizer.detach()
        if _has_cache_slot(config):
            # Anchor the bucket to the config's C-level slot (outside __dict__)
            # and keep only a weakref in global _OP_CACHE so the local cycle
            # (config -> bucket -> metadata.base_config -> config) stays GC-collectible.
            bucket = _ConfigCacheBucket(metadata_cache={}, op_cache={}, weak_values=False)
            object.__setattr__(config, _CACHE_SLOT_NAME, bucket)
            new_entry = _ConfigCacheEntry(
                config_ref=config_ref,
                token=token,
                finalizer=finalizer,
                bucket_ref=weakref.ref(bucket),
                strong_bucket=None,
            )
        else:
            # Non-slot configs cannot anchor the bucket outside __dict__. Keep only
            # weakrefs to cached metadata/operations inside the bucket so global
            # _OP_CACHE never retains a strong reference path back to ``config``.
            bucket = _ConfigCacheBucket(metadata_cache={}, op_cache={}, weak_values=True)
            new_entry = _ConfigCacheEntry(
                config_ref=config_ref,
                token=token,
                finalizer=finalizer,
                bucket_ref=None,
                strong_bucket=bucket,
            )
        _OP_CACHE[config_id] = new_entry
        return bucket


def _put_bounded(cache: dict[tuple[tp.Any, ...], tp.Any], key: tuple[tp.Any, ...], value: tp.Any) -> None:
    """Insert into a bounded default cache, evicting oldest entries when full."""
    with _CACHE_LOCK:
        if key not in cache:
            while len(cache) >= _MAX_DEFAULT_CACHE_SIZE:
                cache.pop(next(iter(cache)), None)
        cache[key] = value


@contextlib.contextmanager
def active_operation_config(config: EasyDeLBaseConfig | None):
    """Bind ``config`` as the active operation config in the current execution context.

    Child :class:`spectrax.Module` instances that do not hold a ``config``
    attribute can call :func:`resolve_operation` or
    :func:`resolve_operation_metadata` with ``config=None`` and automatically
    inherit the enclosing model's configuration.

    Args:
        config: Model configuration to bind, or ``None`` to clear the active
            binding inside this scope.

    Yields:
        The bound ``config``.
    """
    token = _ACTIVE_OP_CONFIG.set(config)
    try:
        yield config
    finally:
        _ACTIVE_OP_CONFIG.reset(token)


def invalidate_operation_cache(config: EasyDeLBaseConfig | None = None) -> None:
    """Invalidate cached operation metadata and instances in O(1).

    Args:
        config: Configuration whose cached entries should be dropped. When
            ``None``, clears the bounded default (config-less) caches.
    """
    if config is None:
        with _CACHE_LOCK:
            _DEFAULT_METADATA_CACHE.clear()
            _DEFAULT_OP_CACHE.clear()
        return

    if _has_cache_slot(config):
        object.__setattr__(config, _CACHE_SLOT_NAME, None)

    config_id = id(config)
    if config_id not in _OP_CACHE:
        return
    with _CACHE_LOCK:
        entry = _OP_CACHE.pop(config_id, None)
        if entry is not None:
            entry.finalizer.detach()


def resolve_operation_metadata(
    config: EasyDeLBaseConfig | None = None,
    *,
    runtime_dtype: jax.typing.DTypeLike | None = None,
    runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
    require_mesh: bool = False,
) -> OperationMetadata:
    """Resolve and cache an :class:`OperationMetadata` without mutating ``config``.

    When ``config`` is ``None``, checks :data:`_ACTIVE_OP_CONFIG` first and
    falls back to a bounded default cache with ``require_mesh=require_mesh``.

    Args:
        config: Optional model configuration. Defaults to the currently active
            context config (if any).
        runtime_dtype: Optional compute dtype override. Defaults to
            ``config.attn_dtype`` (or ``jnp.float32`` when config-less).
        runtime_softmax_dtype: Optional softmax accumulator dtype override.
            Defaults to ``config.attn_softmax_dtype`` (or ``jnp.float32`` when
            config-less).
        require_mesh: When ``True``, require an active or config-bound mesh
            instead of allowing a meshless metadata object. Defaults to
            ``False``.

    Returns:
        Cached :class:`OperationMetadata` matching the resolved configuration,
        dtypes, and active mesh context.
    """
    resolved_config = config if config is not None else _ACTIVE_OP_CONFIG.get()
    config_mesh, ambient_mesh, mesh_key = _resolve_mesh_context(resolved_config)

    if resolved_config is None:
        eff_dtype = jnp.float32 if runtime_dtype is None else runtime_dtype
        eff_softmax_dtype = jnp.float32 if runtime_softmax_dtype is None else runtime_softmax_dtype
        meta_key = (
            _normalize_dtype_key(eff_dtype),
            _normalize_dtype_key(eff_softmax_dtype),
            bool(require_mesh),
            mesh_key,
        )
        cached = _DEFAULT_METADATA_CACHE.get(meta_key)
        if cached is not None and cached.ambient_mesh_match(ambient_mesh):
            hit = cached.get()
            if hit is not None:
                return hit

        metadata = OperationMetadata(
            runtime_dtype=eff_dtype,
            runtime_softmax_dtype=eff_softmax_dtype,
            require_mesh=require_mesh,
        )
        default_entry = _make_cached_metadata(
            metadata,
            config_mesh_match=_is_none,
            ambient_mesh_match=_make_mesh_matcher(ambient_mesh),
            weak=False,
        )
        if default_entry is not None:
            _put_bounded(_DEFAULT_METADATA_CACHE, meta_key, default_entry)
        return metadata

    eff_dtype = getattr(resolved_config, "attn_dtype", jnp.float32) if runtime_dtype is None else runtime_dtype
    eff_softmax_dtype = (
        getattr(resolved_config, "attn_softmax_dtype", jnp.float32)
        if runtime_softmax_dtype is None
        else runtime_softmax_dtype
    )
    meta_key = (
        _normalize_dtype_key(eff_dtype),
        _normalize_dtype_key(eff_softmax_dtype),
        bool(require_mesh),
        mesh_key,
    )
    bucket = _get_or_create_config_bucket(resolved_config)
    if bucket is not None:
        cached = bucket.metadata_cache.get(meta_key)
        if cached is not None and cached.config_mesh_match(config_mesh) and cached.ambient_mesh_match(ambient_mesh):
            hit = cached.get()
            if hit is not None:
                return hit

    metadata = OperationMetadata.from_config(
        resolved_config,
        runtime_dtype=eff_dtype,
        runtime_softmax_dtype=eff_softmax_dtype,
        require_mesh=require_mesh,
    )
    if bucket is not None:
        cached_entry = _make_cached_metadata(
            metadata,
            config_mesh_match=_make_mesh_matcher(config_mesh),
            ambient_mesh_match=_make_mesh_matcher(ambient_mesh),
            weak=bucket.weak_values,
        )
        if cached_entry is not None:
            _put_bucket_entry(bucket.metadata_cache, meta_key, cached_entry, weak=bucket.weak_values)
    return metadata


def resolve_operation(
    name: str,
    config: EasyDeLBaseConfig | None = None,
    *,
    runtime_dtype: jax.typing.DTypeLike | None = None,
    runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
    requires_cache: bool | None = None,
) -> BaseOperation:
    """Resolve and cache any registered :class:`OperationRegistry` operation in one line.

    When ``config`` is ``None``, inherits the active config from
    :func:`active_operation_config` if one is bound; otherwise uses a small
    bounded default cache with ``require_mesh=False``.

    Args:
        name: Registered :class:`OperationRegistry` operation name or alias.
        config: Optional model configuration. Defaults to the currently active
            context config (if any).
        runtime_dtype: Optional compute dtype override. Defaults to
            ``config.attn_dtype`` (or ``jnp.float32`` when config-less).
        runtime_softmax_dtype: Optional softmax accumulator dtype override.
            Defaults to ``config.attn_softmax_dtype`` (or ``jnp.float32`` when
            config-less).
        requires_cache: Optional instance-level override passed to
            :meth:`OperationRegistry.create` (e.g., ``False`` to prevent cache
            discovery from treating a helper op as cache-bearing).

    Returns:
        Cached :class:`BaseOperation` instance.

    Raises:
        ValueError: If ``name`` is not registered in :class:`OperationRegistry`.
    """
    resolved_config = config if config is not None else _ACTIVE_OP_CONFIG.get()
    config_mesh, ambient_mesh, mesh_key = _resolve_mesh_context(resolved_config)
    registry_patched = getattr(OperationRegistry.create, "__func__", None) is not _DEFAULT_REGISTRY_CREATE

    if resolved_config is None:
        eff_dtype = jnp.float32 if runtime_dtype is None else runtime_dtype
        eff_softmax_dtype = jnp.float32 if runtime_softmax_dtype is None else runtime_softmax_dtype
        op_key = (
            name,
            _normalize_dtype_key(eff_dtype),
            _normalize_dtype_key(eff_softmax_dtype),
            requires_cache,
            mesh_key,
        )
        if not registry_patched:
            cached = _DEFAULT_OP_CACHE.get(op_key)
            if cached is not None and cached.ambient_mesh_match(ambient_mesh):
                hit = cached.get()
                if hit is not None:
                    return hit

        metadata = resolve_operation_metadata(
            None,
            runtime_dtype=eff_dtype,
            runtime_softmax_dtype=eff_softmax_dtype,
            require_mesh=False,
        )
        op = OperationRegistry.create(name, metadata, requires_cache=requires_cache)
        if not registry_patched:
            default_op_entry = _make_cached_operation(
                op,
                config_mesh_match=_is_none,
                ambient_mesh_match=_make_mesh_matcher(ambient_mesh),
                weak=False,
            )
            if default_op_entry is not None:
                _put_bounded(_DEFAULT_OP_CACHE, op_key, default_op_entry)
        return op

    eff_dtype = getattr(resolved_config, "attn_dtype", jnp.float32) if runtime_dtype is None else runtime_dtype
    eff_softmax_dtype = (
        getattr(resolved_config, "attn_softmax_dtype", jnp.float32)
        if runtime_softmax_dtype is None
        else runtime_softmax_dtype
    )
    op_key = (
        name,
        _normalize_dtype_key(eff_dtype),
        _normalize_dtype_key(eff_softmax_dtype),
        requires_cache,
        mesh_key,
    )
    bucket = None if registry_patched else _get_or_create_config_bucket(resolved_config)
    if bucket is not None:
        cached = bucket.op_cache.get(op_key)
        if cached is not None and cached.config_mesh_match(config_mesh) and cached.ambient_mesh_match(ambient_mesh):
            hit = cached.get()
            if hit is not None:
                return hit

    metadata = resolve_operation_metadata(
        resolved_config,
        runtime_dtype=eff_dtype,
        runtime_softmax_dtype=eff_softmax_dtype,
        require_mesh=False,
    )
    op = OperationRegistry.create(name, metadata, requires_cache=requires_cache)
    if bucket is not None:
        cached_op_entry = _make_cached_operation(
            op,
            config_mesh_match=_make_mesh_matcher(config_mesh),
            ambient_mesh_match=_make_mesh_matcher(ambient_mesh),
            weak=bucket.weak_values,
        )
        if cached_op_entry is not None:
            _put_bucket_entry(bucket.op_cache, op_key, cached_op_entry, weak=bucket.weak_values)
    return op
