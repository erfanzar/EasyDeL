# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared transport primitives for Eyvan SDK and command clients (lazily loaded)."""

from __future__ import annotations

import importlib
import typing as tp

if tp.TYPE_CHECKING:
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory
    from eyvan.sdk.client.identity import ClientIdentity, resolve_control_plane_identity, resolve_identity
    from eyvan.sdk.client.retry import RetryPolicy
    from eyvan.sdk.client.transport import AsyncApiTransport, EyvanHTTPError, EyvanUnavailableError, SyncApiTransport

_LAZY_EXPORTS: dict[str, str] = {
    "AsyncApiTransport": "eyvan.sdk.client.transport",
    "ClientIdentity": "eyvan.sdk.client.identity",
    "ControlPlaneEndpoint": "eyvan.sdk.client.endpoint",
    "EyvanHTTPError": "eyvan.sdk.client.transport",
    "EyvanUnavailableError": "eyvan.sdk.client.transport",
    "IdempotencyKeyFactory": "eyvan.sdk.client.idempotency",
    "RetryPolicy": "eyvan.sdk.client.retry",
    "SyncApiTransport": "eyvan.sdk.client.transport",
    "resolve_control_plane_identity": "eyvan.sdk.client.identity",
    "resolve_identity": "eyvan.sdk.client.identity",
}

__all__ = (
    "AsyncApiTransport",
    "ClientIdentity",
    "ControlPlaneEndpoint",
    "EyvanHTTPError",
    "EyvanUnavailableError",
    "IdempotencyKeyFactory",
    "RetryPolicy",
    "SyncApiTransport",
    "resolve_control_plane_identity",
    "resolve_identity",
)


def __getattr__(name: str) -> tp.Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
