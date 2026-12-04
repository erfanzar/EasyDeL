# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed socket-exposure policy for the Eyvan API server."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from eyvan._internal.compat import StrEnum
from eyvan.config import EyvanSettings

LOOPBACK_APP_FACTORY = "eyvan.server.api.app:create_loopback_app"
NETWORK_APP_FACTORY = "eyvan.server.api.app:create_network_app"


class ServerExposure(StrEnum):
    """Network exposure inferred from a literal server bind address."""

    LOOPBACK = "loopback"
    NETWORK = "network"


@dataclass(frozen=True, slots=True)
class ServerBindPolicy:
    """Bind address and its security-relevant exposure classification."""

    host: str
    exposure: ServerExposure

    @classmethod
    def from_host(cls, host: str) -> ServerBindPolicy:
        """Classify a literal IP bind address, treating hostnames as network-exposed."""

        normalized = host.strip()
        if not normalized:
            raise ValueError("server bind host must be a non-empty string")
        try:
            address = ipaddress.ip_address(normalized)
        except ValueError:
            exposure = ServerExposure.NETWORK
        else:
            exposure = ServerExposure.LOOPBACK if address.is_loopback else ServerExposure.NETWORK
        return cls(host=normalized, exposure=exposure)

    @property
    def is_loopback(self) -> bool:
        """Return whether this policy binds only to a literal loopback address."""

        return self.exposure is ServerExposure.LOOPBACK

    @property
    def application_factory(self) -> str:
        """Return the reload-safe Uvicorn factory matching this exposure."""

        return LOOPBACK_APP_FACTORY if self.is_loopback else NETWORK_APP_FACTORY


def is_loopback_public_url(public_url: str) -> bool:
    """Return whether ``public_url`` names ``localhost`` or a literal loopback IP address."""

    hostname = urlsplit(public_url.strip()).hostname
    if not hostname:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def loopback_unrestricted_callables(bind: ServerBindPolicy, settings: EyvanSettings) -> bool:
    """Return whether a single-user loopback dev plane defaults to trusting all callable projects."""

    return (
        bind.is_loopback
        and settings.dev_auth_enabled
        and not settings.team_mode
        and not settings.trusted_callable_projects
        and is_loopback_public_url(settings.public_url)
    )


def uvicorn_tls_kwargs(settings: EyvanSettings) -> dict[str, Any]:
    """Return the uvicorn SSL keyword arguments for configured TLS material.

    Empty when either file is unset: uvicorn then serves plaintext, which the
    startup policy only permits for loopback binds or an explicit insecure
    opt-in. Missing files on disk surface as uvicorn's own startup error.
    """

    if not settings.tls_enabled:
        return {}
    assert settings.tls_cert_file is not None
    assert settings.tls_key_file is not None
    return {
        "ssl_certfile": str(settings.tls_cert_file),
        "ssl_keyfile": str(settings.tls_key_file),
    }


__all__ = (
    "LOOPBACK_APP_FACTORY",
    "NETWORK_APP_FACTORY",
    "ServerBindPolicy",
    "ServerExposure",
    "is_loopback_public_url",
    "loopback_unrestricted_callables",
    "uvicorn_tls_kwargs",
)
