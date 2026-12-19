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

"""Shared lightweight helpers and declarative factory for EasyDeL eJKernel adapters."""

from __future__ import annotations

import functools
import inspect
import sys
import typing as tp

import jax
from jax.sharding import Mesh, PartitionSpec

from easydel.utils.helpers import check_bool_flag

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField

__all__ = (
    "EjKernelOperation",
    "coerce_op_config",
    "force_native_runtime",
    "get_operation_config",
    "make_ejkernel_op",
    "resolve_platform",
    "resolve_shard_mesh",
)

_RECURRENT_METADATA = (
    MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
)


def force_native_runtime() -> bool:
    """Return ``True`` when ``FORCE_NATIVE_RUNTIME=1`` forces XLA execution."""
    return check_bool_flag("FORCE_NATIVE_RUNTIME", False)


def get_operation_config(metadata: tp.Any, impl_name: str | tuple[str, ...]) -> tp.Any:
    """Safely read an ejkernel operation config from ``metadata`` across aliases."""
    if metadata is None:
        return None
    getter = getattr(metadata, "get_operation_config", None)
    if not callable(getter):
        return None
    names = impl_name if isinstance(impl_name, tuple) else (impl_name,)
    for key in names:
        cfg = getter(key)
        if cfg is not None:
            return cfg
    return None


def coerce_op_config(metadata: tp.Any, impl_name: str, cfg: tp.Any, cfg_cls: type) -> tp.Any:
    """Coerce an explicit or metadata-attached config into ``cfg_cls`` (or ``None``)."""
    if cfg is None:
        cfg = get_operation_config(metadata, impl_name)
    if cfg is None or isinstance(cfg, cfg_cls):
        return cfg
    fields = getattr(cfg_cls, "__dataclass_fields__", ())
    if isinstance(cfg, dict):
        return cfg_cls(**{k: v for k, v in cfg.items() if k in fields})
    return cfg_cls(**{k: getattr(cfg, k) for k in fields if hasattr(cfg, k)})


def resolve_platform(
    platform: str | None = None,
    *,
    cfg: tp.Any = None,
    default: str | None = None,
) -> str | None:
    """Resolve an ejkernel ``platform`` override while honoring ``FORCE_NATIVE_RUNTIME=1``."""
    if force_native_runtime():
        return "xla"
    if platform is not None:
        return platform
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        if cfg_platform is not None:
            return cfg_platform
    return default


def resolve_shard_mesh(
    metadata: tp.Any,
    mesh: Mesh | None,
    in_specs: tuple[PartitionSpec | None, ...] | None,
    out_specs: tp.Any,
) -> Mesh | None:
    """Attach ``metadata.mesh`` automatically only when explicit ``shard_map`` specs are supplied."""
    if mesh is not None:
        return mesh
    if in_specs is not None and out_specs is not None and metadata is not None:
        return getattr(metadata, "mesh", None)
    return None


@functools.lru_cache(maxsize=256)
def _accepted_kwarg_names(fn: tp.Callable) -> frozenset[str] | None:
    """Return accepted parameter names for ``fn``, or ``None`` if ``fn`` accepts ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return None
    return frozenset(sig.parameters)


class EjKernelOperation(OperationImpl):
    """Declarative base for thin adapters delegating directly to ``ejkernel.modules``."""

    _ejkernel_attr: tp.ClassVar[str] = ""
    _named_scope: tp.ClassVar[str | None] = None
    _pass_platform: tp.ClassVar[bool] = True
    _pass_cfg: tp.ClassVar[bool] = True
    _default_platform: tp.ClassVar[str | None] = None
    _coerce_auto_to_default: tp.ClassVar[bool] = False
    _pass_mesh_specs: tp.ClassVar[bool] = False
    _kw_transforms: tp.ClassVar[dict[str, tp.Callable[[tp.Any], tp.Any]]] = {}

    def _resolve_target_fn(self) -> tp.Callable:
        return getattr(sys.modules[type(self).__module__], self._ejkernel_attr)

    def forward_native(
        self,
        *args,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tp.Any = None,
        **kwargs,
    ) -> tp.Any:
        """Execute the bound ``ejkernel.modules`` operation with EasyDeL config/platform plumbing."""
        fn = self._resolve_target_fn()
        accepted = _accepted_kwarg_names(fn)
        call_kwargs = {k: v for k, v in kwargs.items() if k in accepted} if accepted is not None else dict(kwargs)
        for key, transform in self._kw_transforms.items():
            if key in call_kwargs:
                call_kwargs[key] = transform(call_kwargs[key])

        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        if self._pass_platform:
            resolved_platform = resolve_platform(platform, cfg=resolved_cfg, default=self._default_platform)
            if self._coerce_auto_to_default and resolved_platform in (None, "auto"):
                resolved_platform = self._default_platform
            call_kwargs["platform"] = resolved_platform
        if self._pass_cfg:
            call_kwargs["cfg"] = resolved_cfg
        if self._pass_mesh_specs:
            call_kwargs["mesh"] = resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs)
            call_kwargs["in_specs"] = in_specs
            call_kwargs["out_specs"] = out_specs

        scope = self._named_scope
        if scope is None:
            raw_name = self.get_impl_name()
            primary = raw_name[0] if isinstance(raw_name, tuple) else raw_name
            scope = f"easydel-{primary.replace('_', '-')}-native"
        with jax.named_scope(scope):
            return fn(*args, **call_kwargs)


def make_ejkernel_op(
    class_name: str,
    impl_name: str | tuple[str, ...],
    ejkernel_attr: str,
    *,
    module: str,
    doc: str = "",
    cache_mode: tp.Literal["stateless", "recurrent"] = "stateless",
    pass_platform: bool = True,
    pass_cfg: bool = True,
    default_platform: str | None = None,
    coerce_auto_to_default: bool = False,
    pass_mesh_specs: bool = False,
    named_scope: str | None = None,
    kw_transforms: dict[str, tp.Callable[[tp.Any], tp.Any]] | None = None,
) -> type[EjKernelOperation]:
    """Create and register a declarative :class:`EjKernelOperation` subclass."""
    primary = impl_name[0] if isinstance(impl_name, tuple) else impl_name
    attrs: dict[str, tp.Any] = {
        "__module__": module,
        "__doc__": doc or f"Adapter over eJKernel ``{primary}``.",
        "impl_name": impl_name,
        "_ejkernel_attr": ejkernel_attr,
        "_named_scope": named_scope,
        "_pass_platform": pass_platform,
        "_pass_cfg": pass_cfg,
        "_default_platform": default_platform,
        "_coerce_auto_to_default": coerce_auto_to_default,
        "_pass_mesh_specs": pass_mesh_specs,
        "_kw_transforms": kw_transforms or {},
    }
    if cache_mode == "stateless":
        attrs.update(
            required_metadata=MetadataField.NONE,
            supported_cache=CacheType.any(),
            requires_cache_default=False,
        )
    elif cache_mode == "recurrent":
        from easydel.caching import RecurrentCacheView

        attrs.update(
            required_metadata=_RECURRENT_METADATA,
            optional_metadata=MetadataField.LOGITS_INDICES,
            supported_cache=CacheType.RECURRENT | CacheType.HYBRID,
            cache_view_class=RecurrentCacheView,
            requires_cache_default=True,
        )
    else:
        raise ValueError(f"Unsupported cache_mode: {cache_mode!r}")

    cls = tp.cast(type[EjKernelOperation], type(class_name, (EjKernelOperation,), attrs))
    return OperationRegistry.register(cls)
