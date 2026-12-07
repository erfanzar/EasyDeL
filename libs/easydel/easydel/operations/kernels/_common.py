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

"""Shared lightweight helpers for EasyDeL operation adapters."""

from __future__ import annotations

import typing as tp

from easydel.utils.helpers import check_bool_flag

__all__ = ("force_native_runtime", "get_operation_config", "resolve_platform")


def force_native_runtime() -> bool:
    """Return ``True`` when ``FORCE_NATIVE_RUNTIME=1`` forces XLA execution."""
    return check_bool_flag("FORCE_NATIVE_RUNTIME", False)


def get_operation_config(metadata: tp.Any, impl_name: str | tuple[str, ...]) -> tp.Any:
    """Safely read an ejkernel operation config from ``metadata`` across aliases.

    Args:
        metadata: Operation metadata instance (may be ``None`` or a minimal
            stand-in without ``get_operation_config``).
        impl_name: Registered operation name or tuple of aliases.

    Returns:
        The configured operation config object, or ``None`` if absent.
    """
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


def resolve_platform(
    platform: str | None = None,
    *,
    cfg: tp.Any = None,
    default: str | None = None,
) -> str | None:
    """Resolve an ejkernel ``platform`` override while honoring ``FORCE_NATIVE_RUNTIME=1``.

    Precedence:
    1. ``FORCE_NATIVE_RUNTIME=1`` always returns ``"xla"``.
    2. Explicit per-call ``platform`` when not ``None``.
    3. ``cfg.platform`` (or ``cfg["platform"]``) when not ``None``.
    4. ``default`` (typically ``None``, letting ejkernel auto-select).

    Args:
        platform: Explicit per-call platform override.
        cfg: Optional ejkernel operation config (dataclass or dict).
        default: Fallback platform when neither ``platform`` nor ``cfg`` specifies one.

    Returns:
        Resolved platform string or ``None`` for ejkernel auto-selection.
    """
    if force_native_runtime():
        return "xla"
    if platform is not None:
        return platform
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        if cfg_platform is not None:
            return cfg_platform
    return default
