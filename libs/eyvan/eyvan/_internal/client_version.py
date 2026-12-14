# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Client/server version negotiation for the Eyvan API."""

from __future__ import annotations

from importlib import metadata

from eyvan._version import __version__ as _VERSION

CLIENT_VERSION_HEADER = "X-Eyvan-Client-Version"
_MAX_VERSION_SEGMENTS = 8
_MAX_VERSION_LENGTH = 512


def client_version() -> str:
    """Return the running SDK version from package metadata or source fallback."""

    try:
        return metadata.version("eyvan")
    except metadata.PackageNotFoundError:
        return _VERSION


def parse_version(raw: str | None) -> tuple[int, ...] | None:
    """Parse a dotted numeric version into a comparable tuple, or ``None`` if invalid."""

    if not isinstance(raw, str) or len(raw) > _MAX_VERSION_LENGTH:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    segments = candidate.split(".")
    if len(segments) > _MAX_VERSION_SEGMENTS:
        return None
    numbers: list[int] = []
    for segment in segments:
        if not segment.isdecimal():
            return None
        try:
            numbers.append(int(segment))
        except ValueError:
            return None
    return tuple(numbers)


def validate_minimum_client_version(minimum: str | None) -> None:
    if minimum is not None and parse_version(minimum) is None:
        raise ValueError(f"min_client_version must be dotted integers such as '0.1.0', got {minimum!r}")


def is_client_supported(reported: str | None, minimum: str | None) -> bool:
    floor = parse_version(minimum) if minimum else None
    if floor is None:
        return True
    candidate = parse_version(reported)
    if candidate is None:
        return True
    width = max(len(candidate), len(floor))
    return candidate + (0,) * (width - len(candidate)) >= floor + (0,) * (width - len(floor))


def stale_client_message(reported: str | None, minimum: str) -> str:
    running = reported or "unknown"
    return (
        f"This Eyvan client is version {running}; the control plane requires {minimum} or newer. "
        "Upgrade the client (for example `uv sync` in the workspace, or reinstall the eyvan package) "
        "and retry."
    )
