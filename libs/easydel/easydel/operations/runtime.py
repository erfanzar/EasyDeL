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

"""Identity-keyed WeakRef runtime cache and ContextVar resolver for operations."""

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

_T = tp.TypeVar("_T")
_ACTIVE_OP_CONFIG: ContextVar[EasyDeLBaseConfig | None] = ContextVar("easydel_active_operation_config", default=None)
_MAX_DEFAULT_CACHE_SIZE: tp.Final[int] = 128
_CACHE_SLOT_NAME: tp.Final[str] = "_runtime_op_cache"
_CACHE_LOCK = threading.RLock()
_DEFAULT_REGISTRY_CREATE = OperationRegistry.create.__func__


def _is_none(value: tp.Any) -> bool:
    return value is None


def _has_cache_slot(obj: tp.Any) -> bool:
    return isinstance(getattr(type(obj), _CACHE_SLOT_NAME, None), types.MemberDescriptorType)


def _make_mesh_matcher(mesh: tp.Any) -> tp.Callable[[tp.Any], bool]:
    if mesh is None:
        return _is_none
    try:
        ref = weakref.ref(mesh)
    except TypeError:
        return lambda other, _mesh=mesh: other is _mesh
    return lambda other, _ref=ref: _ref() is other


@dataclasses.dataclass(slots=True)
class _CachedValue(tp.Generic[_T]):
    value: _T | None
    value_ref: weakref.ReferenceType[_T] | None
    config_mesh_match: tp.Callable[[tp.Any], bool]
    ambient_mesh_match: tp.Callable[[tp.Any], bool]

    def get(self) -> _T | None:
        return self.value_ref() if self.value_ref is not None else self.value


def _make_cached_value(
    value: _T,
    *,
    config_mesh_match: tp.Callable[[tp.Any], bool],
    ambient_mesh_match: tp.Callable[[tp.Any], bool],
    weak: bool = False,
) -> _CachedValue[_T] | None:
    if weak:
        try:
            ref = weakref.ref(value)
        except TypeError:
            return None
        return _CachedValue(None, ref, config_mesh_match, ambient_mesh_match)
    return _CachedValue(value, None, config_mesh_match, ambient_mesh_match)


@dataclasses.dataclass
class _ConfigCacheBucket:
    metadata_cache: dict[tuple[tp.Any, ...], _CachedValue[OperationMetadata]]
    op_cache: dict[tuple[tp.Any, ...], _CachedValue[BaseOperation]]
    weak_values: bool = False


@dataclasses.dataclass(slots=True)
class _ConfigCacheEntry:
    config_ref: weakref.ReferenceType[tp.Any]
    token: object
    finalizer: weakref.finalize
    bucket_ref: weakref.ReferenceType[_ConfigCacheBucket] | None
    strong_bucket: _ConfigCacheBucket | None

    def get_bucket(self) -> _ConfigCacheBucket | None:
        return self.bucket_ref() if self.bucket_ref is not None else self.strong_bucket


_OP_CACHE: dict[int, _ConfigCacheEntry] = {}
_DEFAULT_METADATA_CACHE: dict[tuple[tp.Any, ...], _CachedValue[OperationMetadata]] = {}
_DEFAULT_OP_CACHE: dict[tuple[tp.Any, ...], _CachedValue[BaseOperation]] = {}


def _normalize_dtype_key(dtype: tp.Any) -> tp.Any:
    if dtype is None:
        return None
    try:
        return jnp.dtype(dtype)
    except TypeError:
        return dtype


def _get_ambient_mesh() -> MeshLike | None:
    mesh: MeshLike | None = spx.get_incontext_mesh(raise_error=False)
    if mesh is None:
        phys = jax.interpreters.pxla.thread_resources.env.physical_mesh
        if phys is not None and not getattr(phys, "empty", False):
            mesh = phys
    return None if (mesh is None or getattr(mesh, "empty", False)) else mesh


def _peek_config_mesh(config: tp.Any) -> MeshLike | None:
    if config is None:
        return None
    if isinstance(getattr(type(config), "mesh", None), property):
        mesh = config.__dict__.get("_hidden_mesh") if hasattr(config, "__dict__") else None
    else:
        mesh = getattr(config, "mesh", None)
    return mesh if (mesh is not None and not getattr(mesh, "empty", False)) else None


def _resolve_mesh_context(config: tp.Any) -> tuple[MeshLike | None, MeshLike | None, tuple[int | None, int | None]]:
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
    with _CACHE_LOCK:
        current = _OP_CACHE.get(config_id)
        if current is not None and current.token is token:
            _OP_CACHE.pop(config_id, None)


def _get_or_create_config_bucket(config: tp.Any) -> _ConfigCacheBucket | None:
    config_id = id(config)
    entry = _OP_CACHE.get(config_id)
    if entry is not None and entry.config_ref() is config and (bucket := entry.get_bucket()) is not None:
        return bucket

    with _CACHE_LOCK:
        entry = _OP_CACHE.get(config_id)
        if entry is not None and entry.config_ref() is config and (bucket := entry.get_bucket()) is not None:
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
            bucket = _ConfigCacheBucket({}, {}, weak_values=False)
            object.__setattr__(config, _CACHE_SLOT_NAME, bucket)
            new_entry = _ConfigCacheEntry(config_ref, token, finalizer, weakref.ref(bucket), None)
        else:
            bucket = _ConfigCacheBucket({}, {}, weak_values=True)
            new_entry = _ConfigCacheEntry(config_ref, token, finalizer, None, bucket)
        _OP_CACHE[config_id] = new_entry
        return bucket


def _lookup_cached(
    cache: dict[tuple[tp.Any, ...], _CachedValue[_T]],
    key: tuple[tp.Any, ...],
    config_mesh: tp.Any,
    ambient_mesh: tp.Any,
    *,
    check_config_mesh: bool,
) -> _T | None:
    cached = cache.get(key)
    if cached is None:
        return None
    if check_config_mesh and not cached.config_mesh_match(config_mesh):
        return None
    if not cached.ambient_mesh_match(ambient_mesh):
        return None
    return cached.get()


def _store_cached(
    cache: dict[tuple[tp.Any, ...], _CachedValue[_T]],
    key: tuple[tp.Any, ...],
    value: _T,
    *,
    config_mesh: tp.Any,
    ambient_mesh: tp.Any,
    weak: bool,
    bounded: bool,
) -> None:
    entry = _make_cached_value(
        value,
        config_mesh_match=_is_none if bounded else _make_mesh_matcher(config_mesh),
        ambient_mesh_match=_make_mesh_matcher(ambient_mesh),
        weak=weak,
    )
    if entry is None:
        return
    if bounded:
        with _CACHE_LOCK:
            if key not in cache:
                while len(cache) >= _MAX_DEFAULT_CACHE_SIZE:
                    cache.pop(next(iter(cache)), None)
            cache[key] = entry
        return
    if weak and len(cache) >= _MAX_DEFAULT_CACHE_SIZE:
        with _CACHE_LOCK:
            for k in [k for k, v in cache.items() if v.get() is None]:
                cache.pop(k, None)
    cache[key] = entry


def _resolve_dtypes(
    config: tp.Any,
    runtime_dtype: jax.typing.DTypeLike | None,
    runtime_softmax_dtype: jax.typing.DTypeLike | None,
) -> tuple[tp.Any, tp.Any]:
    eff_dtype = (
        (jnp.float32 if config is None else getattr(config, "attn_dtype", jnp.float32))
        if runtime_dtype is None
        else runtime_dtype
    )
    eff_softmax = (
        (jnp.float32 if config is None else getattr(config, "attn_softmax_dtype", jnp.float32))
        if runtime_softmax_dtype is None
        else runtime_softmax_dtype
    )
    return eff_dtype, eff_softmax


@contextlib.contextmanager
def active_operation_config(config: EasyDeLBaseConfig | None):
    """Bind ``config`` as the active operation config in the current ContextVar scope."""
    token = _ACTIVE_OP_CONFIG.set(config)
    try:
        yield config
    finally:
        _ACTIVE_OP_CONFIG.reset(token)


def invalidate_operation_cache(config: EasyDeLBaseConfig | None = None) -> None:
    """Invalidate cached operation metadata and instances in O(1)."""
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
    """Resolve and cache an :class:`OperationMetadata` without mutating ``config``."""
    resolved_config = config if config is not None else _ACTIVE_OP_CONFIG.get()
    config_mesh, ambient_mesh, mesh_key = _resolve_mesh_context(resolved_config)
    eff_dtype, eff_softmax = _resolve_dtypes(resolved_config, runtime_dtype, runtime_softmax_dtype)
    meta_key = (_normalize_dtype_key(eff_dtype), _normalize_dtype_key(eff_softmax), bool(require_mesh), mesh_key)

    if resolved_config is None:
        if (
            hit := _lookup_cached(_DEFAULT_METADATA_CACHE, meta_key, None, ambient_mesh, check_config_mesh=False)
        ) is not None:
            return hit
        metadata = OperationMetadata(
            runtime_dtype=eff_dtype, runtime_softmax_dtype=eff_softmax, require_mesh=require_mesh
        )
        _store_cached(
            _DEFAULT_METADATA_CACHE,
            meta_key,
            metadata,
            config_mesh=None,
            ambient_mesh=ambient_mesh,
            weak=False,
            bounded=True,
        )
        return metadata

    bucket = _get_or_create_config_bucket(resolved_config)
    if bucket is not None:
        hit = _lookup_cached(bucket.metadata_cache, meta_key, config_mesh, ambient_mesh, check_config_mesh=True)
        if hit is not None:
            return hit

    metadata = OperationMetadata.from_config(
        resolved_config, runtime_dtype=eff_dtype, runtime_softmax_dtype=eff_softmax, require_mesh=require_mesh
    )
    if bucket is not None:
        _store_cached(
            bucket.metadata_cache,
            meta_key,
            metadata,
            config_mesh=config_mesh,
            ambient_mesh=ambient_mesh,
            weak=bucket.weak_values,
            bounded=False,
        )
    return metadata


def resolve_operation(
    name: str,
    config: EasyDeLBaseConfig | None = None,
    *,
    runtime_dtype: jax.typing.DTypeLike | None = None,
    runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
    requires_cache: bool | None = None,
) -> BaseOperation:
    """Resolve and cache any registered :class:`OperationRegistry` operation."""
    resolved_config = config if config is not None else _ACTIVE_OP_CONFIG.get()
    config_mesh, ambient_mesh, mesh_key = _resolve_mesh_context(resolved_config)
    registry_patched = getattr(OperationRegistry.create, "__func__", None) is not _DEFAULT_REGISTRY_CREATE
    eff_dtype, eff_softmax = _resolve_dtypes(resolved_config, runtime_dtype, runtime_softmax_dtype)
    op_key = (name, _normalize_dtype_key(eff_dtype), _normalize_dtype_key(eff_softmax), requires_cache, mesh_key)

    if resolved_config is None:
        if not registry_patched:
            hit = _lookup_cached(_DEFAULT_OP_CACHE, op_key, None, ambient_mesh, check_config_mesh=False)
            if hit is not None:
                return hit
        metadata = resolve_operation_metadata(
            None, runtime_dtype=eff_dtype, runtime_softmax_dtype=eff_softmax, require_mesh=False
        )
        op = OperationRegistry.create(name, metadata=metadata, requires_cache=requires_cache)
        if not registry_patched:
            _store_cached(
                _DEFAULT_OP_CACHE, op_key, op, config_mesh=None, ambient_mesh=ambient_mesh, weak=False, bounded=True
            )
        return op

    bucket = None if registry_patched else _get_or_create_config_bucket(resolved_config)
    if bucket is not None:
        hit = _lookup_cached(bucket.op_cache, op_key, config_mesh, ambient_mesh, check_config_mesh=True)
        if hit is not None:
            return hit

    metadata = resolve_operation_metadata(
        resolved_config, runtime_dtype=eff_dtype, runtime_softmax_dtype=eff_softmax, require_mesh=False
    )
    op = OperationRegistry.create(name, metadata=metadata, requires_cache=requires_cache)
    if bucket is not None:
        _store_cached(
            bucket.op_cache,
            op_key,
            op,
            config_mesh=config_mesh,
            ambient_mesh=ambient_mesh,
            weak=bucket.weak_values,
            bounded=False,
        )
    return op
