# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cached process-level provider workload identity resolution for cell agents."""

from __future__ import annotations

import threading
import typing as tp

from eyvan.config import EyvanSettings
from eyvan.identity.metadata import (
    MetadataFetch,
    WorkloadIdentity,
    WorkloadIdentitySource,
    resolve_workload_identity,
)

_LOCK = threading.Lock()
_CACHED: WorkloadIdentity | None = None


def agent_workload_identity(
    settings: EyvanSettings,
    *,
    fetch: MetadataFetch | None = None,
    refresh: bool = False,
) -> WorkloadIdentity:
    """Return this agent host's provider-asserted identity (never caching ``UNKNOWN``)."""

    global _CACHED
    with _LOCK:
        if _CACHED is not None and not refresh:
            return _CACHED
        identity = resolve_workload_identity(
            enabled=settings.provider_metadata_identity_enabled,
            timeout_s=settings.provider_metadata_identity_timeout_s,
            fetch=fetch,
        )
        if identity.source is not WorkloadIdentitySource.UNKNOWN:
            _CACHED = identity
        return identity


def reset_agent_workload_identity() -> None:
    """Clear the cached agent workload identity."""

    global _CACHED
    with _LOCK:
        _CACHED = None


def describe_agent_workload_identity(identity: WorkloadIdentity) -> str:
    """Return one operator-safe log line describing ``identity``."""

    return identity.describe()


__all__: tp.Final[tuple[str, ...]] = (
    "agent_workload_identity",
    "describe_agent_workload_identity",
    "reset_agent_workload_identity",
)
