# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Safe, compact diagnostics for external capacity-provider failures."""

from __future__ import annotations

import json
import re

from eyvan.capacity.audit import redact_provider_diagnostic
from eyvan.capacity.drivers.base import provider_failure_from_diagnostic

_GCLOUD_MESSAGE = re.compile(r'"message"\s*:\s*"(?P<message>(?:\\.|[^"\\])*)"', re.DOTALL)
_ANSI_CONTROL_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SAFE_DIAGNOSTIC_LIMIT = 500
_PROVIDER_ERROR_MARKERS = (
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
)
_LOWER_MARKERS = (
    "secretmanager.secrets.",
    "testiampermissions",
    "cannot bind native-worker secrets",
    "spot preemption",
    "queue admission",
    "admission denied",
)


def safe_provider_diagnostic(raw: str | None) -> str | None:
    """Return one bounded operator-safe provider diagnostic line."""

    if raw is None:
        return None
    if (match := _GCLOUD_MESSAGE.search(raw)) is not None:
        try:
            message = json.loads(f'"{match.group("message")}"')
        except json.JSONDecodeError:
            message = None
        if isinstance(message, str) and (compact := _compact_diagnostic(message)) is not None:
            return compact

    for line in reversed(raw.splitlines()):
        compact = _compact_diagnostic(line)
        if compact is not None and _is_safe_provider_diagnostic(compact):
            return compact
    return "Capacity provider rejected the request; inspect Eyvan controller logs for details."


def _compact_diagnostic(value: str) -> str | None:
    without_ansi = _ANSI_CONTROL_SEQUENCE.sub(" ", value)
    sanitized = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in without_ansi)
    compact = " ".join(sanitized.split())
    return redact_provider_diagnostic(compact)[:_SAFE_DIAGNOSTIC_LIMIT] if compact else None


def _is_safe_provider_diagnostic(value: str) -> bool:
    normalized = value.casefold()
    return (
        provider_failure_from_diagnostic(value) is not None
        or normalized.startswith(("the cell agent could not be reached", "error:"))
        or any(marker in normalized for marker in _LOWER_MARKERS)
        or ("missing:" in normalized and ("grant roles/" in normalized or "--role=roles/" in normalized))
        or any(marker in value for marker in _PROVIDER_ERROR_MARKERS)
    )


__all__ = ("redact_provider_diagnostic", "safe_provider_diagnostic")
