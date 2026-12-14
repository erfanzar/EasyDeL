# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Zero-dependency value types and validators for Google Colab CLI runtimes."""

from __future__ import annotations

import re
import typing as tp
from pathlib import PurePosixPath

from eyvan._internal.compat import StrEnum


class ColabAccelerator(StrEnum):
    """Canonical accelerator identifiers accepted by ``google-colab-cli``."""

    CPU = "cpu"
    T4 = "T4"
    L4 = "L4"
    A100 = "A100"
    H100 = "H100"
    G4 = "G4"
    V5E1 = "v5e1"
    V6E1 = "v6e1"


class COLAB_GPUS(StrEnum):
    """GPU accelerator types exposed by Google Colab runtimes."""

    T4 = "T4"
    L4 = "L4"
    A100 = "A100"
    H100 = "H100"
    G4 = "G4"


class COLAB_TPUS(StrEnum):
    """TPU accelerator types exposed by Google Colab runtimes."""

    V5E1 = "v5e1"
    V6E1 = "v6e1"


ColabAuthMode: tp.TypeAlias = tp.Literal["oauth2", "adc"]
ColabAcceleratorKind: tp.TypeAlias = tp.Literal["gpu", "tpu", "cpu"]
COLAB_AUTH_MODES: tuple[str, ...] = ("oauth2", "adc")

_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_COLAB_ENDPOINT_SCHEME = "colab://"
_ACCELERATOR_MAP: dict[str, tuple[str, ColabAcceleratorKind]] = {
    "cpu": (ColabAccelerator.CPU.value, "cpu"),
    "t4": (ColabAccelerator.T4.value, "gpu"),
    "l4": (ColabAccelerator.L4.value, "gpu"),
    "a100": (ColabAccelerator.A100.value, "gpu"),
    "h100": (ColabAccelerator.H100.value, "gpu"),
    "g4": (ColabAccelerator.G4.value, "gpu"),
    "v5e1": (ColabAccelerator.V5E1.value, "tpu"),
    "v5e-1": (ColabAccelerator.V5E1.value, "tpu"),
    "v6e1": (ColabAccelerator.V6E1.value, "tpu"),
    "v6e-1": (ColabAccelerator.V6E1.value, "tpu"),
}


def normalize_colab_accelerator(
    value: str | ColabAccelerator | COLAB_GPUS | COLAB_TPUS,
) -> tuple[str, ColabAcceleratorKind]:
    """Validate and normalize a Colab accelerator name to ``(canonical_type, kind)``."""

    if not isinstance(value, str):
        raise ValueError("Colab accelerator type must be a string or ColabAccelerator/COLAB_GPUS/COLAB_TPUS value")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Colab accelerator type must be non-empty")
    key = cleaned.lower()
    if key.startswith(("colab-", "colab_")):
        key = key[6:]
    resolved = _ACCELERATOR_MAP.get(key)
    if resolved is None:
        valid = ", ".join(item.value for item in ColabAccelerator)
        raise ValueError(f"unsupported Colab accelerator {value!r}; choose one of: {valid}")
    return resolved


def validate_colab_session_name(name: str) -> str:
    """Validate a Colab CLI session identifier (rejects option injection and path characters)."""

    if not isinstance(name, str) or not _SESSION_NAME_RE.fullmatch(name):
        raise ValueError(
            "Colab session name must be 1-64 characters starting with a letter or digit "
            "and containing only letters, digits, dots, underscores, or hyphens"
        )
    return name


def validate_colab_remote_path(path: str) -> str:
    """Validate an absolute POSIX path inside a Colab runtime."""

    if not isinstance(path, str) or not path.startswith("/") or any(ch in path for ch in ("\x00", "\n", "\r")):
        raise ValueError("Colab remote path must be a single-line absolute POSIX path without NUL bytes")
    posix = PurePosixPath(path)
    if ".." in posix.parts:
        raise ValueError(f"Colab remote path must not contain '..' traversal segments: {path!r}")
    return str(posix)


def validate_colab_packages(packages: tp.Sequence[str]) -> tuple[str, ...]:
    """Validate pip/uv requirement specs before passing them to ``colab install``."""

    if isinstance(packages, (str, bytes)) or not isinstance(packages, tp.Sequence):
        raise ValueError("Colab packages must be a sequence of requirement strings")
    validated: list[str] = []
    for raw in packages:
        if not isinstance(raw, str):
            raise ValueError("Colab package requirements must be strings")
        spec = raw.strip()
        if not spec or any(ch in spec for ch in ("\x00", "\n", "\r")):
            raise ValueError(f"invalid Colab package requirement {raw!r}")
        if spec.startswith("-"):
            raise ValueError(f"Colab package requirement {spec!r} must not start with '-' (CLI option injection)")
        validated.append(spec)
    return tuple(validated)


def format_colab_endpoint(session: str) -> str:
    """Format a canonical ``colab://<session>`` execution endpoint."""

    return f"{_COLAB_ENDPOINT_SCHEME}{validate_colab_session_name(session)}"


def parse_colab_endpoint(endpoint: str) -> str:
    """Parse and validate a ``colab://<session>`` execution endpoint."""

    if not isinstance(endpoint, str) or not endpoint.startswith(_COLAB_ENDPOINT_SCHEME):
        raise ValueError(f"Colab execution endpoint must start with {_COLAB_ENDPOINT_SCHEME!r}, got {endpoint!r}")
    session = endpoint[len(_COLAB_ENDPOINT_SCHEME) :].strip()
    if "/" in session:
        raise ValueError(f"Colab execution endpoint must not contain path segments: {endpoint!r}")
    return validate_colab_session_name(session)


__all__ = (
    "COLAB_AUTH_MODES",
    "COLAB_GPUS",
    "COLAB_TPUS",
    "ColabAccelerator",
    "ColabAcceleratorKind",
    "ColabAuthMode",
    "format_colab_endpoint",
    "normalize_colab_accelerator",
    "parse_colab_endpoint",
    "validate_colab_packages",
    "validate_colab_remote_path",
    "validate_colab_session_name",
)
