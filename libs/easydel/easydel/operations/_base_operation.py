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

"""Backend-dispatching base class, capabilities, and registry for EasyDeL operations."""

from __future__ import annotations

import dataclasses
import functools
import typing as tp
from abc import ABC, abstractmethod

import jax
from eformer.loggings import get_logger

from easydel.utils.helpers import check_bool_flag

from ._operation_meta import OperationMetadata
from .requirements import CacheType, ExecutionMode, MetadataField, OperationRequirements

__all__ = ["BaseOperation", "OperationCapabilities", "OperationRegistry"]

logger = get_logger("EasyDeL-BaseOperation")


@dataclasses.dataclass(frozen=True, slots=True)
class OperationCapabilities:
    """Declarative capability flags describing an operation's runtime contracts."""

    supports_chunked_local_attention: bool = False
    accepts_return_attention_weights: bool = False
    preserves_none_precision: bool = False
    requires_sdpa_for_multihost_varlen: bool = False
    supports_prefix_shared: bool = False
    supports_prefix_shared_grouped: bool = False


class BaseOperation(ABC):
    """Abstract base for kernel-style operations with backend-specific dispatch.

    Subclasses may declare ``impl_name`` and requirement class attributes instead
    of overriding :meth:`get_impl_name` / :meth:`get_requirements`, and only need
    to implement :meth:`forward_native` (other ``forward_*`` hooks default to it).
    """

    metadata: OperationMetadata | None = None

    impl_name: tp.ClassVar[str | tuple[str, ...] | None] = None
    requirements_name: tp.ClassVar[str | None] = None
    required_metadata: tp.ClassVar[MetadataField] = MetadataField.basic()
    optional_metadata: tp.ClassVar[MetadataField] = MetadataField.NONE
    supported_cache: tp.ClassVar[CacheType | None] = None
    preferred_cache: tp.ClassVar[CacheType | None] = None
    requires_cache_default: tp.ClassVar[bool] = True
    cache_view_class: tp.ClassVar[type | None] = None
    capabilities: tp.ClassVar[OperationCapabilities] = OperationCapabilities()

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the unique registered name(s) identifying this implementation."""
        if cls.impl_name is not None:
            return cls.impl_name
        raise NotImplementedError(f"{cls.__name__} must define `impl_name` or override `get_impl_name()`.")

    @classmethod
    def get_capabilities(cls) -> OperationCapabilities:
        """Return the declarative :class:`OperationCapabilities` for this operation."""
        return cls.capabilities

    @abstractmethod
    def get_impl_metadata(self) -> OperationMetadata:
        """Return the :class:`OperationMetadata` carried by this instance."""

    @classmethod
    def get_requirements(cls, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationRequirements:
        """Declare metadata fields and cache types required by this operation."""
        del mode
        name = cls.requirements_name
        if name is None:
            raw = cls.get_impl_name()
            name = raw[0] if isinstance(raw, tuple) else raw
        return OperationRequirements.create(
            name=name,
            required_metadata=cls.required_metadata,
            optional_metadata=cls.optional_metadata,
            supported_cache=CacheType.any() if cls.supported_cache is None else cls.supported_cache,
            preferred_cache=cls.preferred_cache,
            requires_cache=cls.requires_cache_default,
            cache_view_class=cls.cache_view_class,
        )

    def current_backend(self) -> tp.Literal["tpu", "gpu", "cpu"]:
        """Return the current JAX default backend string."""
        return jax.default_backend()  # type: ignore[return-value]

    def resolve_ejkernel_platform(
        self,
        cfg: tp.Any = None,
        explicit_platform: str | None = None,
        *,
        use_metadata_platform: bool = True,
    ) -> str | None:
        """Resolve eJKernel platform precedence honoring ``FORCE_NATIVE_RUNTIME=1``."""
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            return "xla"

        def _normalize(value: tp.Any) -> str | None:
            if value is None:
                return None
            raw = str(getattr(value, "value", value)).strip().lower()
            if not raw or raw in ("auto", "jax"):
                return None
            return raw

        if explicit_platform is not None:
            return _normalize(explicit_platform)
        if cfg is not None:
            cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
            if (normalized := _normalize(cfg_platform)) is not None:
                return normalized
        if use_metadata_platform and self.metadata is not None:
            meta_platform = getattr(self.metadata, "platform", None)
            if (normalized := _normalize(meta_platform)) is not None:
                return normalized
        return None

    @abstractmethod
    def forward_native(self, *args, **kwargs) -> tp.Any:
        """Backend-agnostic implementation (also used when ``FORCE_NATIVE_RUNTIME=1``)."""

    def forward_tpu(self, *args, **kwargs) -> tp.Any:
        return self.forward_native(*args, **kwargs)

    def forward_tt(self, *args, **kwargs) -> tp.Any:
        return self.forward_native(*args, **kwargs)

    def forward_cpu(self, *args, **kwargs) -> tp.Any:
        return self.forward_native(*args, **kwargs)

    def forward_gpu(self, *args, **kwargs) -> tp.Any:
        return self.forward_native(*args, **kwargs)

    def forward_rocm(self, *args, **kwargs) -> tp.Any:
        return self.forward_gpu(*args, **kwargs)

    def forward_cuda(self, *args, **kwargs) -> tp.Any:
        return self.forward_gpu(*args, **kwargs)

    def __call__(self, *args, **kwargs) -> tp.Any:
        """Dispatch to the backend-appropriate ``forward_*`` method."""
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            return self.forward_native(*args, **kwargs)

        match self.metadata.backend:
            case self.EasyDeLBackends.TPU:
                logger.debug("Calling into TPU exec")
                return self.forward_tpu(*args, **kwargs)
            case self.EasyDeLBackends.GPU:
                logger.debug("Calling into GPU exec")
                return self.forward_gpu(*args, **kwargs)
            case self.EasyDeLBackends.TT:
                logger.debug("Calling into TT exec")
                return self.forward_tt(*args, **kwargs)
            case self.EasyDeLBackends.CPU:
                logger.debug("Calling into CPU exec")
                return self.forward_native(*args, **kwargs)
            case _:
                raise RuntimeError(f"unknown backend at OperationImpl! {self.metadata.backend}")

    @functools.cached_property
    def EasyDeLBackends(self):
        """Lazy import of :class:`easydel.infra.etils.EasyDeLBackends`."""
        from easydel.infra.etils import EasyDeLBackends

        return EasyDeLBackends


_I = tp.TypeVar("ICa", bound=BaseOperation)


class OperationRegistry:
    """Class-level registry of :class:`BaseOperation` implementations."""

    _registry: tp.ClassVar[dict[str, type[BaseOperation]]] = {}

    @classmethod
    def register(cls, impl_cls: type[_I]) -> type[_I]:
        """Register ``impl_cls`` under every name returned by ``get_impl_name()``."""
        impl_names_raw = impl_cls.get_impl_name()
        impl_names = impl_names_raw if isinstance(impl_names_raw, list | tuple) else (impl_names_raw,)
        for impl_name in impl_names:
            if impl_name in cls._registry:
                logger.warning(f"Operation implementation '{impl_name}' already registered. Overwriting.")
            cls._registry[impl_name] = impl_cls
            logger.debug(f"Registered attention implementation: {impl_name}")
        return impl_cls

    @classmethod
    def get(cls, impl_name: str) -> type[BaseOperation]:
        """Look up an operation implementation class by registered name."""
        if impl_name not in cls._registry:
            raise ValueError(
                f"Operation implementation '{impl_name}' not found. "
                f"Available implementations: {list(cls._registry.keys())}"
            )
        return cls._registry[impl_name]

    @classmethod
    def create(
        cls,
        impl_name: str,
        metadata: OperationMetadata,
        requires_cache: bool | None = None,
    ) -> BaseOperation:
        """Instantiate an operation implementation with optional instance-level ``requires_cache`` override."""
        instance = cls.get(impl_name)(metadata)
        if requires_cache is not None:
            instance._requires_cache_override = requires_cache
        return instance

    @classmethod
    def list_implementations(cls) -> list[str]:
        """Return all registered operation implementation names."""
        return list(cls._registry.keys())
