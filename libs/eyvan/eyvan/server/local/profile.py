# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only paths and secrets used by a single-machine Eyvan profile."""

from __future__ import annotations

import secrets
from pathlib import Path

from eyvan._internal.owner_only_store import OwnerOnlyFileStore

DEFAULT_LOCAL_CONTROL_PLANE_PATH = Path("~/.eyvan/control-plane.json")
DEFAULT_LOCAL_ARTIFACT_TOKEN_KEY_PATH = Path("~/.eyvan/artifact-token.key")


def owner_only_store(
    path: Path | str,
    error_type: type[Exception],
    file_label: str,
    max_bytes: int,
    *,
    directory_label: str = "local Eyvan profile directory",
    temp_suffix: str = "",
) -> OwnerOnlyFileStore:
    kw = dict(error_type=error_type, file_label=file_label, directory_label=directory_label, max_bytes=max_bytes)
    return OwnerOnlyFileStore(path, temp_suffix=temp_suffix, **kw)


class LocalProfileSecretError(RuntimeError):
    """A local Eyvan secret path is missing, malformed, or unsafe."""


class LocalArtifactTokenKeyStore:
    """Create and load the stable artifact-transfer HMAC key for one local profile."""

    def __init__(self, path: Path | str = DEFAULT_LOCAL_ARTIFACT_TOKEN_KEY_PATH):
        self._store = owner_only_store(path, LocalProfileSecretError, "local artifact token key", 32)
        self.path = self._store.path

    def load_or_create(self) -> bytes:
        self._store.prepare_parent_directory()
        try:
            return self._load()
        except FileNotFoundError:
            key = secrets.token_bytes(32)
            try:
                self._store.create_exclusive(key)
            except FileExistsError:
                return self._load()
            return key

    def _load(self) -> bytes:
        key = self._store.read_bytes()
        if len(key) != 32:
            raise LocalProfileSecretError(f"local artifact token key {self.path} must contain exactly 32 bytes")
        return key
