# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Expiring, dispatch-fenced capabilities for reading mounted workload secrets."""

from __future__ import annotations

import time
import typing as tp
from dataclasses import dataclass

from eyvan.artifacts._capability_tokens import InvalidCapabilityToken, KeyringTokenSigner, require_int
from eyvan.identity.rotation import CapabilityKeyring

SECRET_TOKEN_VERSION = "eyvs1"
READ_SECRET = "read_secret"


class InvalidSecretToken(InvalidCapabilityToken):
    """Raised when a secret capability token is unusable for the request."""


@dataclass(frozen=True, slots=True)
class SecretTokenClaims:
    """Verified claims carried by a secret-read capability."""

    workload_id: str
    org_id: str
    project_id: str
    attempt: int
    generation: int
    dispatch_fence: str
    name: str
    issued_at: int
    expires_at: int


class SecretCapabilitySigner(KeyringTokenSigner):
    """Issue and verify expiring capabilities an attempt uses to fetch mounted secrets."""

    _VERSION = SECRET_TOKEN_VERSION
    _SECRET_NAME = "secret capability secret"
    _EMPTY_MATERIALS_ERROR = InvalidSecretToken
    _EMPTY_MATERIALS_MESSAGE = "secret capability has no verifiable signing material"
    _CLAIM_KEYS = frozenset(SecretTokenClaims.__dataclass_fields__) | {"action", "version"}
    _CLAIM_VERSION = 2
    _ACTION = READ_SECRET
    _ACTION_DESC = "a secret read"
    _LABEL = "secret capability"
    _CLAIM_ERROR = InvalidSecretToken

    def __init__(
        self, secret: bytes | CapabilityKeyring, *, ttl_seconds: float, clock: tp.Callable[[], float] = time.time
    ) -> None:
        super().__init__(secret, clock=clock)
        if ttl_seconds <= 0:
            raise ValueError("a secret capability requires a positive TTL")
        self._ttl_seconds = float(ttl_seconds)

    def issue(
        self,
        *,
        workload_id: str,
        org_id: str,
        project_id: str,
        attempt: int,
        generation: int,
        dispatch_fence: str,
        name: str,
    ) -> str:
        """Mint an expiring capability for one secret mount of one fenced dispatch."""
        if not all((workload_id, org_id, project_id, dispatch_fence, name)):
            msg = "a secret capability requires a workload, organization, project, dispatch fence, and mount name"
            raise ValueError(msg)
        require_int(attempt, "a secret capability requires a positive attempt")
        require_int(generation, "a secret capability requires a positive generation")
        issued_at = int(self._clock())
        claims: dict[str, object] = {
            "action": READ_SECRET,
            "attempt": attempt,
            "dispatch_fence": dispatch_fence,
            "expires_at": issued_at + int(self._ttl_seconds),
            "generation": generation,
            "issued_at": issued_at,
        }
        claims.update(
            {"name": name, "org_id": org_id, "project_id": project_id, "version": 2, "workload_id": workload_id}
        )
        return self._sign_claims(claims)

    def verify(self, token: str, *, workload_id: str, org_id: str, project_id: str) -> SecretTokenClaims:
        """Verify authenticity, scope, claim schema, and expiry of a secret capability."""
        claims = self._verify_scoped(token, workload_id)
        if claims.get("org_id") != org_id or claims.get("project_id") != project_id:
            raise InvalidSecretToken("secret capability was issued for a different project")
        err = InvalidSecretToken
        attempt = require_int(claims.get("attempt"), "secret capability has an invalid attempt", error_cls=err)
        gen = require_int(claims.get("generation"), "secret capability has an invalid generation", error_cls=err)
        fence = claims.get("dispatch_fence")
        name = claims.get("name")
        if not isinstance(fence, str) or not fence:
            raise InvalidSecretToken("secret capability has no dispatch fence")
        if not isinstance(name, str) or not name:
            raise InvalidSecretToken("secret capability names no mount")
        msg = "secret capability has an invalid validity window"
        issued_at = require_int(claims.get("issued_at"), msg, minimum=None, error_cls=err)
        expires_at = require_int(claims.get("expires_at"), msg, minimum=None, error_cls=err)
        if self._clock() >= expires_at:
            raise InvalidSecretToken("secret capability has expired")
        return SecretTokenClaims(workload_id, org_id, project_id, attempt, gen, fence, name, issued_at, expires_at)


__all__ = ("READ_SECRET", "SECRET_TOKEN_VERSION", "InvalidSecretToken", "SecretCapabilitySigner", "SecretTokenClaims")
