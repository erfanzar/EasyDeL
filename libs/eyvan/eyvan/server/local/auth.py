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

from eyvan._internal.owner_only_store import OwnerOnlyFileStore

DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH = Path("~/.eyvan/local-development-credential")
LOCAL_DEVELOPMENT_CREDENTIAL_HEADER = "X-Eyvan-Local-Credential"
#: The refusal a loopback plane answers when it holds a development credential
#: the caller did not present. Shared with the SDK so a client can recognize
#: exactly this refusal and diagnose it, instead of string-matching a guess.
LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL = "local Eyvan development credential is required"
_CREDENTIAL_BYTES = 32
_MAX_CREDENTIAL_BYTES = 128


class LocalDevelopmentCredentialError(RuntimeError):
    """A local Eyvan development credential is missing, malformed, or unsafe."""


@dataclass(frozen=True, slots=True)
class LocalDevelopmentCredential:
    """A bearer-equivalent secret for one owner's loopback Eyvan profile."""

    value: str = field(repr=False)

    def __post_init__(self) -> None:
        _validate_credential_value(self.value)

    def matches(self, presented: str | None) -> bool:
        """Return whether an HTTP header value matches this credential in constant time.

        The credential is canonical base64url, so a non-ASCII header can never
        match it -- and ``compare_digest`` answers non-ASCII ``str`` with
        ``TypeError``. A caller's garbage header must come back as a mismatch
        (401), never as a server error (500).
        """

        if presented is None:
            return False
        try:
            return secrets.compare_digest(self.value, presented)
        except TypeError:
            return False


class LocalDevelopmentCredentialStore:
    """Create and read the owner-only credential used by automatic loopback auth."""

    def __init__(self, path: Path | str = DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH):
        self._store = OwnerOnlyFileStore(
            path,
            error_type=LocalDevelopmentCredentialError,
            file_label="local Eyvan development credential",
            directory_label="local Eyvan profile directory",
            max_bytes=_MAX_CREDENTIAL_BYTES,
            temp_suffix="",
        )
        self.path = self._store.path

    def load(self) -> LocalDevelopmentCredential:
        """Load the existing credential without creating profile state.

        Raises:
            FileNotFoundError: The automatic loopback server has not initialized this profile.
            LocalDevelopmentCredentialError: The credential file is malformed or not owner-only.
        """

        encoded = self._store.read_bytes()
        try:
            return LocalDevelopmentCredential(encoded.decode("ascii"))
        except UnicodeDecodeError as exc:
            raise LocalDevelopmentCredentialError(
                f"local Eyvan development credential {self.path} must contain ASCII data"
            ) from exc

    def load_if_present(self) -> LocalDevelopmentCredential | None:
        """Return the existing credential, or ``None`` before a loopback server has initialized it."""

        try:
            return self.load()
        except FileNotFoundError:
            return None

    def load_or_create(self) -> LocalDevelopmentCredential:
        """Return the stable credential, creating it once with owner-only permissions."""

        self._store.prepare_parent_directory()
        try:
            return self.load()
        except FileNotFoundError:
            return self._create_or_load()

    def _create_or_load(self) -> LocalDevelopmentCredential:
        """Atomically create a new credential or use a concurrent creator's credential."""

        credential = LocalDevelopmentCredential(_encode_credential(secrets.token_bytes(_CREDENTIAL_BYTES)))
        try:
            self._store.create_exclusive(credential.value.encode("ascii"))
        except FileExistsError:
            return self.load()
        return credential


def _encode_credential(raw: bytes) -> str:
    """Encode one fixed-length random credential for safe use in an HTTP header."""

    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _validate_credential_value(value: str) -> None:
    """Validate the canonical fixed-length base64url credential representation."""

    try:
        decoded = base64.b64decode(value + "=", altchars=b"-_", validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise LocalDevelopmentCredentialError("local Eyvan development credential is malformed") from exc
    if len(decoded) != _CREDENTIAL_BYTES or _encode_credential(decoded) != value:
        raise LocalDevelopmentCredentialError("local Eyvan development credential is malformed")


__all__ = (
    "DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH",
    "LOCAL_DEVELOPMENT_CREDENTIAL_HEADER",
    "LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL",
    "LocalDevelopmentCredential",
    "LocalDevelopmentCredentialError",
    "LocalDevelopmentCredentialStore",
)
