# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only credentials for Eyvan's automatic loopback development mode."""

from __future__ import annotations

import base64
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from eyvan.server.local.profile import owner_only_store

DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH = Path("~/.eyvan/local-development-credential")
LOCAL_DEVELOPMENT_CREDENTIAL_HEADER = "X-Eyvan-Local-Credential"
LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL = "local Eyvan development credential is required"
_CREDENTIAL_BYTES, _MAX_CREDENTIAL_BYTES = 32, 128


class LocalDevelopmentCredentialError(RuntimeError):
    """A local Eyvan development credential is missing, malformed, or unsafe."""


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


@dataclass(frozen=True, slots=True)
class LocalDevelopmentCredential:
    """A bearer-equivalent secret for one owner's loopback Eyvan profile."""

    value: str = field(repr=False)

    def __post_init__(self) -> None:
        try:
            decoded = base64.b64decode(self.value + "=", altchars=b"-_", validate=True)
        except (ValueError, UnicodeEncodeError) as exc:
            raise LocalDevelopmentCredentialError("local Eyvan development credential is malformed") from exc
        if len(decoded) != _CREDENTIAL_BYTES or _encode(decoded) != self.value:
            raise LocalDevelopmentCredentialError("local Eyvan development credential is malformed")

    def matches(self, presented: str | None) -> bool:
        """Constant-time comparison returning False for missing or non-ASCII headers."""
        if presented is None:
            return False
        try:
            return secrets.compare_digest(self.value, presented)
        except TypeError:
            return False


class LocalDevelopmentCredentialStore:
    """Create and read the owner-only credential used by automatic loopback auth."""

    def __init__(self, path: Path | str = DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH):
        self._store = owner_only_store(
            path, LocalDevelopmentCredentialError, "local Eyvan development credential", _MAX_CREDENTIAL_BYTES
        )
        self.path = self._store.path

    def load(self) -> LocalDevelopmentCredential:
        try:
            return LocalDevelopmentCredential(self._store.read_bytes().decode("ascii"))
        except UnicodeDecodeError as exc:
            raise LocalDevelopmentCredentialError(
                f"local Eyvan development credential {self.path} must contain ASCII data"
            ) from exc

    def load_if_present(self) -> LocalDevelopmentCredential | None:
        try:
            return self.load()
        except FileNotFoundError:
            return None

    def load_or_create(self) -> LocalDevelopmentCredential:
        self._store.prepare_parent_directory()
        try:
            return self.load()
        except FileNotFoundError:
            cred = LocalDevelopmentCredential(_encode(secrets.token_bytes(_CREDENTIAL_BYTES)))
            try:
                self._store.create_exclusive(cred.value.encode("ascii"))
            except FileExistsError:
                return self.load()
            return cred
