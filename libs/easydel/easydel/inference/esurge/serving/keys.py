# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Private, atomic, stable API-key file storage for eSurge serving."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
import tempfile
from pathlib import Path

MIN_KEY_LENGTH = 32
_HARDLINK_UNSUPPORTED_ERRNOS = frozenset({errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV, errno.EINVAL})


class ApiKeyFileError(RuntimeError):
    """Raised when the API-key file is unreadable, insecure, empty, or too short."""


def _check_private(path: Path) -> None:
    st = path.stat()
    mode = st.st_mode
    if not stat.S_ISREG(mode):
        raise ApiKeyFileError(f"{path} is not a regular file")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ApiKeyFileError(f"{path} is owned by uid {st.st_uid}, expected current user uid {os.getuid()}")
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ApiKeyFileError(f"{path} is accessible to other users (mode {stat.S_IMODE(mode):o}); chmod 600 it")


def _write_and_sync(fd: int, key: str) -> None:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(key + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _create_key_file(path: Path) -> bool:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = f"sk-{secrets.token_urlsafe(48)}"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        _write_and_sync(fd, key)
        try:
            os.link(tmp_name, path)
            return True
        except FileExistsError:
            return False
        except OSError as link_exc:
            if link_exc.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                raise
            try:
                excl_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return False
            _write_and_sync(excl_fd, key)
            return True
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)


def load_or_create_api_key(path: str | Path) -> tuple[str, bool]:
    """Read the serving API key from ``path``, creating it atomically (mode 0600) if absent."""
    path = Path(path).expanduser()
    created = False
    if not path.exists():
        try:
            created = _create_key_file(path)
        except OSError as exc:
            raise ApiKeyFileError(f"cannot create API key file {path}: {exc}") from exc
    try:
        _check_private(path)
        key = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ApiKeyFileError(f"cannot read API key file {path}: {exc}") from exc
    if len(key) < MIN_KEY_LENGTH or any(ch.isspace() for ch in key):
        raise ApiKeyFileError(f"{path} must hold one key of at least {MIN_KEY_LENGTH} non-space characters")
    return key, created
