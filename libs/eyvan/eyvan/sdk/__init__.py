# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compatibility exports for Eyvan's typed SDK clients (lazily loaded)."""

from __future__ import annotations

import importlib
import typing as tp

if tp.TYPE_CHECKING:
    from eyvan.sdk.client.async_client import AsyncEyvanClient
    from eyvan.sdk.client.callables import EyvanCallableSubmitter
    from eyvan.sdk.client.identity import ClientIdentity
    from eyvan.sdk.client.sync import EyvanClient

_LAZY_EXPORTS: dict[str, str] = {
    "AsyncEyvanClient": "eyvan.sdk.client.async_client",
    "ClientIdentity": "eyvan.sdk.client.identity",
    "EyvanCallableSubmitter": "eyvan.sdk.client.callables",
    "EyvanClient": "eyvan.sdk.client.sync",
}

__all__ = ("AsyncEyvanClient", "ClientIdentity", "EyvanCallableSubmitter", "EyvanClient")


def __getattr__(name: str) -> tp.Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
