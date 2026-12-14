# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Google Colab CLI (``google-colab-cli``) provider primitives for Eyvan."""

from __future__ import annotations

import importlib
import typing as tp

from eyvan.capacity.providers.colab.types import (
    COLAB_AUTH_MODES,
    COLAB_GPUS,
    COLAB_TPUS,
    ColabAccelerator,
    ColabAcceleratorKind,
    ColabAuthMode,
    format_colab_endpoint,
    normalize_colab_accelerator,
    parse_colab_endpoint,
    validate_colab_packages,
    validate_colab_remote_path,
    validate_colab_session_name,
)

if tp.TYPE_CHECKING:
    from eyvan.capacity.providers.colab.cli import (
        ColabCliError,
        ColabCliRuntime,
        ColabCommandResult,
        ColabCommandRunner,
        classify_colab_error,
    )

_CLI_LAZY_EXPORTS: tp.Final[frozenset[str]] = frozenset(
    {
        "ColabCliError",
        "ColabCliRuntime",
        "ColabCommandResult",
        "ColabCommandRunner",
        "classify_colab_error",
    }
)


def __getattr__(name: str) -> tp.Any:
    if name in _CLI_LAZY_EXPORTS:
        module = importlib.import_module("eyvan.capacity.providers.colab.cli")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = (
    "COLAB_AUTH_MODES",
    "COLAB_GPUS",
    "COLAB_TPUS",
    "ColabAccelerator",
    "ColabAcceleratorKind",
    "ColabAuthMode",
    "ColabCliError",
    "ColabCliRuntime",
    "ColabCommandResult",
    "ColabCommandRunner",
    "classify_colab_error",
    "format_colab_endpoint",
    "normalize_colab_accelerator",
    "parse_colab_endpoint",
    "validate_colab_packages",
    "validate_colab_remote_path",
    "validate_colab_session_name",
)
