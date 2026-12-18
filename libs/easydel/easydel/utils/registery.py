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

"""Thread-safe, category-based class registry for EasyDeL plugins."""

import threading
import typing as tp
from collections.abc import Callable, Sequence

from eformer.loggings import get_logger

_T = tp.TypeVar("_T")
_CategoryType = str | tp.Literal["trainer", "trainer-arguments", "serve", "model", "optimizer", "scheduler"]
logger = get_logger(__name__)


class RegistryError(Exception):
    """Base exception for Registry errors."""


class Registry:
    """Process-global, RLock-guarded registry mapping ``(category, impl_name)`` to classes."""

    _registry: tp.ClassVar[dict[_CategoryType, dict[str, type]]] = {}
    _lock: tp.ClassVar[threading.RLock] = threading.RLock()
    _metadata: tp.ClassVar[dict[_CategoryType, dict[str, dict[str, tp.Any]]]] = {}

    @classmethod
    def _wakeup(cls) -> Exception | None:
        wakeup_error: Exception | None = None
        try:
            from easydel import inference, infra, layers, modules, operations, trainers  # noqa  # pyright: ignore[reportUnusedImport]
        except Exception as exc:
            wakeup_error = exc
            logger.debug("Registry wakeup failed while importing EasyDeL built-ins.", exc_info=True)
        try:
            from easydel import environments  # noqa  # pyright: ignore[reportUnusedImport]
        except Exception:
            logger.debug("Optional environments registry wakeup failed.", exc_info=True)
        return wakeup_error

    @classmethod
    def register(
        cls,
        category: _CategoryType,
        impl_names: str | Sequence[str] | None = None,
        metadata: dict[str, tp.Any] | None = None,
        overwrite: bool = False,
    ) -> Callable[[type[_T]], type[_T]]:
        """Decorator registering a class under ``impl_names`` (or ``cls.__name__`` when ``None``)."""
        return lambda _cls: cls.do_register(
            category, _cls.__name__ if impl_names is None else impl_names, _cls, metadata, overwrite
        )

    @classmethod
    def do_register(
        cls,
        category: _CategoryType,
        impl_names: str | Sequence[str],
        impl_cls: type[_T],
        metadata: dict[str, tp.Any] | None = None,
        overwrite: bool = False,
    ) -> type[_T]:
        """Register ``impl_cls`` under one or more names in ``category`` and return it unchanged."""
        if not category:
            raise ValueError("Category cannot be empty")
        if not impl_cls:
            raise ValueError("Implementation class cannot be None")
        names = [impl_names] if isinstance(impl_names, str) else impl_names
        if not isinstance(names, Sequence):
            raise ValueError(f"impl_names must be str or sequence, got {type(impl_names)}")
        if not names:
            raise ValueError("Must provide at least one implementation name")

        with cls._lock:
            bucket, meta_bucket = cls._registry.setdefault(category, {}), cls._metadata.setdefault(category, {})
            for impl_name in names:
                if not impl_name:
                    raise ValueError("Implementation name cannot be empty")
                if impl_name in bucket:
                    if not overwrite:
                        raise RegistryError(
                            f"Implementation '{impl_name}' already registered in category '{category}'. Use overwrite=True to replace."
                        )
                    logger.warning(f"Overwriting implementation '{impl_name}' in category '{category}'")
                bucket[impl_name], meta_bucket[impl_name] = impl_cls, metadata or {}
                logger.debug(f"Registered {category} implementation: {impl_name}")
        return impl_cls

    @classmethod
    def register_as(
        cls,
        category: _CategoryType,
        impl_names: str | Sequence[str],
        metadata: dict[str, tp.Any] | None = None,
        overwrite: bool = False,
    ) -> Callable[[type[_T]], type[_T]]:
        """Decorator registering a class under explicit ``impl_names`` in ``category``."""
        return cls.register(category, impl_names, metadata, overwrite)

    @classmethod
    def unregister(cls, category: _CategoryType, impl_name: str, raise_if_missing: bool = True) -> type | None:
        """Remove ``impl_name`` from ``category`` (dropping empty categories) and return the class."""
        with cls._lock:
            if (bucket := cls._registry.get(category)) is None:
                if raise_if_missing:
                    raise RegistryError(f"Category '{category}' not found")
                return None
            if impl_name not in bucket:
                if raise_if_missing:
                    raise RegistryError(f"Implementation '{impl_name}' not found in category '{category}'")
                return None
            impl_cls = bucket.pop(impl_name)
            cls._metadata[category].pop(impl_name, None)
            logger.debug(f"Unregistered {category} implementation: {impl_name}")
            if not bucket:
                del cls._registry[category], cls._metadata[category]
            return impl_cls

    @classmethod
    def get(cls, category: _CategoryType, impl_name: str, default: type[_T] | None = None) -> type[_T] | None:
        """Return the registered class for ``(category, impl_name)``, or ``default``."""
        with cls._lock:
            return cls._registry.get(category, {}).get(impl_name, default)

    @classmethod
    def get_or_raise(cls, category: _CategoryType, impl_name: str, wakeup: bool = True) -> type:
        """Return the registered class for ``(category, impl_name)`` or raise :class:`RegistryError`."""
        wakeup_error = cls._wakeup() if wakeup else None
        if (impl_cls := cls.get(category, impl_name)) is not None:
            return impl_cls
        available = cls.list_implementations(category)
        if wakeup_error is not None:
            raise RegistryError(
                f"Implementation '{impl_name}' not found in category '{category}' after registry wakeup failed. "
                f"Available: {available}. Wakeup error: {type(wakeup_error).__name__}: {wakeup_error}"
            ) from wakeup_error
        raise RegistryError(f"Implementation '{impl_name}' not found in category '{category}'. Available: {available}")

    @classmethod
    def exists(cls, category: _CategoryType, impl_name: str) -> bool:
        """Return ``True`` if ``impl_name`` is registered in ``category``."""
        with cls._lock:
            return impl_name in cls._registry.get(category, {})

    @classmethod
    def get_metadata(cls, category: _CategoryType, impl_name: str) -> dict[str, tp.Any] | None:
        """Return the metadata dict registered for ``(category, impl_name)``, or ``None``."""
        with cls._lock:
            return cls._metadata.get(category, {}).get(impl_name)

    @classmethod
    def list_categories(cls) -> list[_CategoryType]:
        """Return a snapshot list of registered categories."""
        with cls._lock:
            return list(cls._registry)

    @classmethod
    def list_implementations(cls, category: _CategoryType) -> list[str]:
        """Return a snapshot list of implementation names in ``category``."""
        with cls._lock:
            return list(cls._registry.get(category, {}))

    @classmethod
    def get_category_registry(cls, category: _CategoryType, wakeup: bool = True) -> dict[str, type]:
        """Return a shallow copy of ``{name: cls}`` for ``category``."""
        if wakeup:
            cls._wakeup()
        with cls._lock:
            return dict(cls._registry.get(category, {}))

    @classmethod
    def clear(cls, category: _CategoryType | None = None) -> None:
        """Clear one ``category`` or the entire registry when ``category`` is ``None``."""
        with cls._lock:
            if category is None:
                cls._registry.clear()
                cls._metadata.clear()
            elif category in cls._registry:
                del cls._registry[category]
                cls._metadata.pop(category, None)

    @classmethod
    def create(cls, category: _CategoryType, impl_name: str, *args, **kwargs) -> tp.Any:
        """Instantiate the registered implementation for ``(category, impl_name)``."""
        return cls.get_or_raise(category, impl_name)(*args, **kwargs)

    @classmethod
    def info(cls) -> dict[str, tp.Any]:
        """Return summary statistics and per-category implementation listings."""
        with cls._lock:
            return {
                "categories": len(cls._registry),
                "total_implementations": sum(len(i) for i in cls._registry.values()),
                "details": {c: {"count": len(i), "implementations": list(i)} for c, i in cls._registry.items()},
            }
