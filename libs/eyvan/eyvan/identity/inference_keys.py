# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Seal and verify shared inference deployment API keys at rest.

One deployment key authenticates clients at ``/inference/v1`` and is shared with
every replica in that deployment so all replicas accept the same Bearer /
``x-api-key`` credential. Only AES-256-GCM ciphertext (bound to
``deployment_id`` as associated data) and a SHA-256 lookup digest are persisted;
plaintext keys never appear in workload environment specs or logs.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_INFO = b"eyvan inference deployment api key v1"
_PREFIX = "v1:"
_NONCE_BYTES = 12
_KEY_PREFIX = "eyv_inf_"
MAX_INFERENCE_API_KEY_CHARS = 4096


class InferenceKeyError(RuntimeError):
    """A stored inference deployment key cannot be opened."""


class InferenceKeySealer:
    """Encrypt and decrypt inference deployment API keys from one server secret."""

    def __init__(self, server_secret: bytes) -> None:
        if len(server_secret) < 16:
            raise ValueError("the server secret is too short to derive an inference key")
        derived = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_INFO).derive(server_secret)
        self._aead = AESGCM(derived)

    def __repr__(self) -> str:
        return "InferenceKeySealer(<redacted>)"

    def seal(self, deployment_id: str, api_key: str) -> str:
        """Return the stored ciphertext of ``api_key`` bound to ``deployment_id``."""

        validated = validate_inference_api_key(api_key)
        nonce = secrets.token_bytes(_NONCE_BYTES)
        sealed = self._aead.encrypt(nonce, validated.encode("utf-8"), deployment_id.encode("utf-8"))
        return _PREFIX + base64.urlsafe_b64encode(nonce + sealed).decode("ascii")

    def open(self, deployment_id: str, ciphertext: str) -> str:
        """Return the plaintext key without leaking key material in errors."""

        if not ciphertext.startswith(_PREFIX):
            raise InferenceKeyError("the stored inference API key has an unknown format")
        try:
            raw = base64.urlsafe_b64decode(ciphertext[len(_PREFIX) :].encode("ascii"))
            if len(raw) <= _NONCE_BYTES:
                raise ValueError("truncated ciphertext")
            plain = self._aead.decrypt(raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], deployment_id.encode("utf-8"))
        except (InvalidTag, ValueError):
            raise InferenceKeyError(
                "the stored inference API key cannot be decrypted; rotate the deployment key or verify the server secret"
            ) from None
        return plain.decode("utf-8")


def generate_inference_api_key() -> str:
    """Mint one high-entropy shared inference deployment API key."""

    return f"{_KEY_PREFIX}{secrets.token_urlsafe(32)}"


def hash_inference_api_key(api_key: str) -> str:
    """Return the lowercase SHA-256 hex digest used for O(1) router lookup."""

    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_inference_api_key_digest(presented_key: str, expected_sha256: str) -> bool:
    """Constant-time check of ``presented_key`` against a persisted SHA-256 digest."""

    return hmac.compare_digest(hash_inference_api_key(presented_key), expected_sha256)


def inference_api_key_prefix(api_key: str) -> str:
    """Return a non-secret display hint (first 14 chars) for dashboards and audit rows."""

    key = api_key.strip()
    if len(key) <= 14:
        return f"{key[:4]}..." if len(key) > 4 else "..."
    return f"{key[:14]}..."


def validate_inference_api_key(api_key: str) -> str:
    """Trim and validate one inference API key without echoing it in errors."""

    key = api_key.strip()
    if not key:
        raise ValueError("the inference API key is empty")
    if len(key) < 12:
        raise ValueError("the inference API key must be at least 12 characters")
    if len(key) > MAX_INFERENCE_API_KEY_CHARS or any(ch.isspace() for ch in key):
        raise ValueError("the inference API key must be one token without whitespace, at most 4096 characters")
    return key


__all__ = (
    "MAX_INFERENCE_API_KEY_CHARS",
    "InferenceKeyError",
    "InferenceKeySealer",
    "generate_inference_api_key",
    "hash_inference_api_key",
    "inference_api_key_prefix",
    "validate_inference_api_key",
    "verify_inference_api_key_digest",
)
