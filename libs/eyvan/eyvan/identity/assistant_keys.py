# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Seal assistant provider API keys at rest with HKDF-SHA256 + AES-256-GCM."""

from __future__ import annotations

import base64
import secrets
import typing as tp

if tp.TYPE_CHECKING:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_PREFIX, _NONCE_BYTES, MAX_API_KEY_CHARS = "v1:", 12, 4096


class _AeadKeySealer:
    """Base AES-256-GCM sealer that defers ``cryptography`` imports until seal/open."""

    _INFO: tp.ClassVar[bytes]
    _ERROR_TYPE: tp.ClassVar[type[RuntimeError]]
    _ERRORS: tp.ClassVar[tuple[str, str, str]]

    def __init__(self, server_secret: bytes) -> None:
        if len(server_secret) < 16:
            raise ValueError(self._ERRORS[0])
        self._secret, self._aead = bytes(server_secret), tp.cast("AESGCM | None", None)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(<redacted>)"

    def _get_aead(self) -> AESGCM:
        if self._aead is None:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            from cryptography.hazmat.primitives.kdf.hkdf import HKDF

            self._aead = AESGCM(HKDF(hashes.SHA256(), 32, None, self._INFO).derive(self._secret))
        return self._aead

    def _seal(self, aad: str, plaintext: str) -> str:
        nonce = secrets.token_bytes(_NONCE_BYTES)
        sealed = self._get_aead().encrypt(nonce, plaintext.encode("utf-8"), aad.encode("utf-8"))
        return _PREFIX + base64.urlsafe_b64encode(nonce + sealed).decode("ascii")

    def _open(self, aad: str, ciphertext: str) -> str:
        if not ciphertext.startswith(_PREFIX):
            raise self._ERROR_TYPE(self._ERRORS[1])
        from cryptography.exceptions import InvalidTag

        try:
            raw = base64.urlsafe_b64decode(ciphertext[len(_PREFIX) :].encode("ascii"))
            if len(raw) <= _NONCE_BYTES:
                raise ValueError("truncated ciphertext")
            return self._get_aead().decrypt(raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], aad.encode("utf-8")).decode("utf-8")
        except (InvalidTag, ValueError):
            raise self._ERROR_TYPE(self._ERRORS[2]) from None


def _validate_token_key(
    api_key: str, *, label: str, max_chars: int, min_chars: int = 1, space_word: str = "whitespace"
) -> str:
    key = api_key.strip()
    if not key:
        raise ValueError(f"the {label} is empty")
    if len(key) < min_chars:
        raise ValueError(f"the {label} must be at least {min_chars} characters")
    if len(key) > max_chars or any(ch.isspace() for ch in key):
        raise ValueError(f"the {label} must be one token without {space_word}, at most {max_chars} characters")
    return key


class AssistantKeyError(RuntimeError):
    """A stored key cannot be opened (the server secret changed, or the record was altered)."""


class AssistantKeySealer(_AeadKeySealer):
    _INFO = b"eyvan assistant provider api key v1"
    _ERROR_TYPE = AssistantKeyError
    _ERRORS = (
        "the server secret is too short to derive an assistant key",
        "the stored assistant provider key has an unknown format",
        "the stored assistant provider key cannot be decrypted; the server secret may have changed, "
        "so a fleet admin must enter the key again",
    )

    def seal(self, provider_id: str, api_key: str) -> str:
        return self._seal(provider_id, api_key)

    def open(self, provider_id: str, ciphertext: str) -> str:
        return self._open(provider_id, ciphertext)


def validate_api_key(api_key: str) -> str:
    return _validate_token_key(api_key, label="API key", max_chars=MAX_API_KEY_CHARS, space_word="spaces")
