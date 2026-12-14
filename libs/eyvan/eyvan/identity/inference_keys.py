# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Seal and verify shared inference deployment API keys at rest."""

from __future__ import annotations

import hmac
import secrets

from eyvan.identity.assistant_keys import _AeadKeySealer, _validate_token_key
from eyvan.identity.team_secrets import token_hash as hash_inference_api_key

_KEY_PREFIX, MAX_INFERENCE_API_KEY_CHARS = "eyv_inf_", 4096


class InferenceKeyError(RuntimeError):
    """A stored inference deployment key cannot be opened."""


class InferenceKeySealer(_AeadKeySealer):
    """Encrypt and decrypt inference deployment API keys from one server secret."""

    _INFO = b"eyvan inference deployment api key v1"
    _ERROR_TYPE = InferenceKeyError
    _ERRORS = (
        "the server secret is too short to derive an inference key",
        "the stored inference API key has an unknown format",
        "the stored inference API key cannot be decrypted; rotate the deployment key or verify the server secret",
    )

    def seal(self, deployment_id: str, api_key: str) -> str:
        return self._seal(deployment_id, validate_inference_api_key(api_key))

    def open(self, deployment_id: str, ciphertext: str) -> str:
        return self._open(deployment_id, ciphertext)


def generate_inference_api_key() -> str:
    return f"{_KEY_PREFIX}{secrets.token_urlsafe(32)}"


def verify_inference_api_key_digest(presented_key: str, expected_sha256: str) -> bool:
    return hmac.compare_digest(hash_inference_api_key(presented_key), expected_sha256)


def inference_api_key_prefix(api_key: str) -> str:
    key = api_key.strip()
    return f"{key[:14]}..." if len(key) > 14 else (f"{key[:4]}..." if len(key) > 4 else "...")


def validate_inference_api_key(api_key: str) -> str:
    return _validate_token_key(api_key, label="inference API key", max_chars=MAX_INFERENCE_API_KEY_CHARS, min_chars=12)
