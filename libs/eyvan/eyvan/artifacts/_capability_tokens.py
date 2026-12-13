# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared HMAC capability token encoding, verification, and keyring signer base."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
import typing as tp

from eyvan.identity.rotation import CapabilityKeyring, StaticCredential

MINIMUM_SECRET_BYTES = 32
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_INVALID_MSG = "invalid capability token"


class InvalidCapabilityToken(ValueError):
    """Raised when a capability token is malformed, unsigned, or out of scope."""


def encode_segment(payload: bytes) -> str:
    """Base64url-encode without padding."""
    return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


def decode_segment(value: str) -> bytes:
    """Decode a canonical unpadded base64url segment, rejecting malleable encodings."""
    if not value or not _SEGMENT_RE.fullmatch(value):
        raise InvalidCapabilityToken(_INVALID_MSG)
    try:
        decoded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except (ValueError, TypeError) as exc:
        raise InvalidCapabilityToken(_INVALID_MSG) from exc
    if not hmac.compare_digest(encode_segment(decoded), value):
        raise InvalidCapabilityToken(_INVALID_MSG)
    return decoded


def sign_claims(secret: bytes, version: str, claims: tp.Mapping[str, object]) -> str:
    """Render ``version.payload.signature`` over canonically ordered JSON claims."""
    encoded = encode_segment(json.dumps(dict(claims), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())
    sig = encode_segment(hmac.new(secret, f"{version}.{encoded}".encode(), hashlib.sha256).digest())
    return f"{version}.{encoded}.{sig}"


def verify_signature(secret: bytes, version: str, token: str) -> dict[str, object]:
    """Verify the HMAC signature and return decoded claims without interpreting them."""
    if not isinstance(token, str) or len(parts := token.split(".")) != 3 or parts[0] != version:
        raise InvalidCapabilityToken(_INVALID_MSG)
    expected = hmac.new(secret, f"{version}.{parts[1]}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, decode_segment(parts[2])):
        raise InvalidCapabilityToken(_INVALID_MSG)
    try:
        claims = json.loads(decode_segment(parts[1]))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidCapabilityToken(_INVALID_MSG) from exc
    if not isinstance(claims, dict):
        raise InvalidCapabilityToken(_INVALID_MSG)
    return claims


def require_secret(secret: bytes, name: str) -> bytes:
    """Reject a signing secret shorter than ``MINIMUM_SECRET_BYTES``."""
    if not isinstance(secret, bytes) or len(secret) < MINIMUM_SECRET_BYTES:
        raise ValueError(f"{name} must contain at least {MINIMUM_SECRET_BYTES} bytes")
    return secret


def require_int(value: object, msg: str, *, minimum: int | None = 1, error_cls: type[Exception] = ValueError) -> int:
    """Validate a non-boolean integer, optionally at or above ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or (minimum is not None and value < minimum):
        raise error_cls(msg)
    return value


def constant_time_text_equal(left: str, right: str) -> bool:
    """Compare two UTF-8 strings in constant time."""
    return hmac.compare_digest(left.encode(), right.encode())


class KeyringTokenSigner:
    """Base keyring-backed capability signer supporting rotation overlap windows."""

    _VERSION: str
    _SECRET_NAME: str
    _EMPTY_MATERIALS_ERROR: type[InvalidCapabilityToken] = InvalidCapabilityToken
    _EMPTY_MATERIALS_MESSAGE: str = "capability signer has no verifiable signing material"
    _CLAIM_KEYS: frozenset[str] = frozenset()
    _CLAIM_VERSION: int = 1
    _ACTION: str = ""
    _ACTION_DESC: str = ""
    _LABEL: str = "capability"
    _CLAIM_ERROR: type[InvalidCapabilityToken] = InvalidCapabilityToken

    def __init__(self, secret: bytes | CapabilityKeyring, *, clock: tp.Callable[[], float] = time.time) -> None:
        cred: CapabilityKeyring = (
            StaticCredential(require_secret(secret, self._SECRET_NAME)) if isinstance(secret, bytes) else secret
        )
        self._keyring = cred
        self._clock = clock

    def _sign_claims(self, claims: tp.Mapping[str, object]) -> str:
        return sign_claims(self._keyring.signing_material(), self._VERSION, claims)

    def _verify_keyring(self, token: str) -> dict[str, object]:
        if not isinstance(token, str) or len(parts := token.split(".")) != 3 or parts[0] != self._VERSION:
            raise InvalidCapabilityToken(_INVALID_MSG)
        if not (materials := self._keyring.verification_materials()):
            raise self._EMPTY_MATERIALS_ERROR(self._EMPTY_MATERIALS_MESSAGE)
        for material in materials:
            try:
                return verify_signature(material, self._VERSION, token)
            except InvalidCapabilityToken:
                continue
        raise InvalidCapabilityToken(_INVALID_MSG)

    def _verify_scoped(self, token: str, workload_id: str) -> dict[str, object]:
        claims = self._verify_keyring(token)
        if set(claims) != self._CLAIM_KEYS:
            raise self._CLAIM_ERROR(f"{self._LABEL} has unexpected claims")
        if claims.get("version") != self._CLAIM_VERSION or claims.get("action") != self._ACTION:
            raise self._CLAIM_ERROR(f"{self._LABEL} does not grant {self._ACTION_DESC}")
        if claims.get("workload_id") != workload_id:
            raise self._CLAIM_ERROR(f"{self._LABEL} belongs to a different workload")
        return claims


__all__ = (
    "MINIMUM_SECRET_BYTES",
    "InvalidCapabilityToken",
    "KeyringTokenSigner",
    "constant_time_text_equal",
    "decode_segment",
    "encode_segment",
    "require_int",
    "require_secret",
    "sign_claims",
    "verify_signature",
)
