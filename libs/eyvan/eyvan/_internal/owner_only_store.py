# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only POSIX file storage with O_NOFOLLOW, 0600 permissions, and atomic durability."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

from eyvan._internal.workspace import create_private_directory


class OwnerOnlyFileStore:
    """Read, atomically create, or atomically replace one owner-only POSIX secret file.

    Preserves fail-closed POSIX invariants across callers:
    - Parent directory and target file are opened with ``O_NOFOLLOW`` (and
      ``O_DIRECTORY`` for directories) and checked via ``os.fstat`` on the open
      file descriptor rather than path-based races.
    - Both directory (``0o700``) and file (``0o600``) must be owned by the
      current OS UID with no group or world permission bits (``0o077 == 0``).
    - Writes go to a same-directory ``mkstemp`` file with ``os.fchmod(0o600)``,
      looped ``os.write``, and ``os.fsync(fd)`` before atomic publication via
      ``os.link`` (exclusive create) or ``os.replace`` (replacement), followed
      by ``os.fsync`` of the parent directory descriptor.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        error_type: type[Exception],
        file_label: str,
        directory_label: str,
        max_bytes: int,
        temp_suffix: str = ".tmp",
    ) -> None:
        self.path = Path(path).expanduser()
        self._error_type = error_type
        self._file_label = file_label
        self._directory_label = directory_label
        self._max_bytes = max_bytes
        self._temp_suffix = temp_suffix

    def read_bytes(self) -> bytes:
        """Validate parent and file ownership/permissions, then read bounded bytes."""

        self.validate_existing_parent_directory()
        descriptor = self._open_existing()
        try:
            self._validate_file(os.fstat(descriptor))
            return self._read_descriptor(descriptor)
        finally:
            os.close(descriptor)

    def prepare_parent_directory(self) -> None:
        """Create and secure the directory holding this owner-only file."""

        parent = self.path.parent
        try:
            create_private_directory(parent)
            descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as exc:
            raise self._error_type(f"could not prepare {self._directory_label} {parent}: {exc}") from exc
        try:
            self._validate_directory(os.fstat(descriptor), require_owner_only=False)
            os.fchmod(descriptor, 0o700)
            self._validate_directory(os.fstat(descriptor), require_owner_only=True)
        except OSError as exc:
            raise self._error_type(f"could not secure {self._directory_label} {parent}: {exc}") from exc
        finally:
            os.close(descriptor)

    def validate_existing_parent_directory(self) -> None:
        """Reject a parent directory that another OS user can inspect or replace."""

        parent = self.path.parent
        try:
            descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise self._error_type(f"could not open {self._directory_label} {parent}: {exc}") from exc
        try:
            self._validate_directory(os.fstat(descriptor), require_owner_only=True)
        finally:
            os.close(descriptor)

    def validate_existing_file_if_present(self) -> None:
        """Validate an existing destination file before a replacement write."""

        try:
            descriptor = self._open_existing()
        except FileNotFoundError:
            return
        try:
            self._validate_file(os.fstat(descriptor))
        finally:
            os.close(descriptor)

    def replace_atomically(self, payload: bytes) -> None:
        """Write a complete owner-only document before atomically replacing the destination."""

        temporary_path = self._write_temporary(payload)
        try:
            self.validate_existing_file_if_present()
            os.replace(temporary_path, self.path)
            temporary_path = None
            self.fsync_parent_directory()
        except OSError as exc:
            raise self._error_type(f"could not persist {self._file_label} {self.path}: {exc}") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def create_exclusive(self, payload: bytes, *, validate_on_exists: bool = False) -> None:
        """Atomically link a complete temporary document into place without replacing an existing file."""

        temporary_path = self._write_temporary(payload)
        try:
            # A hard link publishes complete bytes without replacing a concurrent winner.
            os.link(temporary_path, self.path)
        except FileExistsError as exc:
            if validate_on_exists:
                self.validate_existing_file_if_present()
            raise FileExistsError(f"{self._file_label} {self.path} already exists") from exc
        except OSError as exc:
            raise self._error_type(f"could not create {self._file_label} {self.path}: {exc}") from exc
        finally:
            temporary_path.unlink(missing_ok=True)
        self.fsync_parent_directory()

    def fsync_parent_directory(self) -> None:
        """Persist the directory entry after creating or replacing the file."""

        parent = self.path.parent
        try:
            descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as exc:
            raise self._error_type(f"could not open {self._directory_label} {parent} for syncing: {exc}") from exc
        try:
            os.fsync(descriptor)
        except OSError as exc:
            raise self._error_type(f"could not sync {self._directory_label} {parent}: {exc}") from exc
        finally:
            os.close(descriptor)

    def _validate_directory(self, metadata: os.stat_result, *, require_owner_only: bool) -> None:
        """Ensure the parent directory is a real directory owned by this OS user."""

        if not stat.S_ISDIR(metadata.st_mode):
            raise self._error_type(f"{self._directory_label} {self.path.parent} must be a real directory")
        if metadata.st_uid != os.getuid():
            raise self._error_type(f"{self._directory_label} {self.path.parent} must be owned by this user")
        if require_owner_only and stat.S_IMODE(metadata.st_mode) & 0o077:
            raise self._error_type(f"{self._directory_label} {self.path.parent} must not be group- or world-accessible")

    def _open_existing(self) -> int:
        """Open the target file without following symlinks."""

        try:
            return os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise self._error_type(f"could not open {self._file_label} {self.path}: {exc}") from exc

    def _validate_file(self, metadata: os.stat_result) -> None:
        """Reject files that another OS user could observe or replace."""

        if not stat.S_ISREG(metadata.st_mode):
            raise self._error_type(f"{self._file_label} {self.path} must be a regular file")
        if metadata.st_uid != os.getuid():
            raise self._error_type(f"{self._file_label} {self.path} must be owned by this user")
        if stat.S_IMODE(metadata.st_mode) & 0o077:
            raise self._error_type(f"{self._file_label} {self.path} must not be group- or world-readable")

    def _read_descriptor(self, descriptor: int) -> bytes:
        """Read one bounded payload from an already validated descriptor."""

        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(descriptor, 4096):
            total += len(chunk)
            if total > self._max_bytes:
                raise self._error_type(f"{self._file_label} {self.path} is too large")
            chunks.append(chunk)
        return b"".join(chunks)

    def _write_temporary(self, payload: bytes) -> Path:
        """Persist an owner-only temporary document in the target directory."""

        descriptor = -1
        temporary_path: Path | None = None
        completed = False
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.",
                suffix=self._temp_suffix,
                dir=self.path.parent,
            )
            temporary_path = Path(temporary_name)
            os.fchmod(descriptor, 0o600)
            self._write_all_and_sync(descriptor, payload)
            self._validate_file(os.fstat(descriptor))
            os.close(descriptor)
            descriptor = -1
            completed = True
            return temporary_path
        except self._error_type:
            raise
        except OSError as exc:
            raise self._error_type(f"could not prepare {self._file_label} {self.path}: {exc}") from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if not completed and temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _write_all_and_sync(self, descriptor: int, payload: bytes) -> None:
        """Write and sync a complete payload to one private file descriptor."""

        try:
            offset = 0
            while offset < len(payload):
                written = os.write(descriptor, payload[offset:])
                if written <= 0:
                    raise self._error_type(f"could not persist {self._file_label} {self.path}")
                offset += written
            os.fsync(descriptor)
        except OSError as exc:
            raise self._error_type(f"could not persist {self._file_label} {self.path}: {exc}") from exc


__all__ = ("OwnerOnlyFileStore",)
