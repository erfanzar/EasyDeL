# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Append-only object-store access shared by the tracking writer and tracker."""

from __future__ import annotations

import os
import re
import secrets
import stat
import typing as tp
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from eyvan.track._format import ensure


class TrackingStoreError(RuntimeError):
    """A store operation failed for a reason other than a missing key."""


class SegmentConflictError(TrackingStoreError):
    """A key already exists with different content; segments are immutable."""


class TrackingSizeLimitError(TrackingStoreError):
    """An object or HTTP response exceeds the bounded store-read budget."""


MAX_OBJECT_BYTES = 256 * 1024 * 1024
_STORE_ROOTS = frozenset(("tracking", "eyvan-tracking", "eyvan_tracking", "run-tracking", "run_tracking"))
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SCOPE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _read_bounded(handle: tp.BinaryIO) -> bytes:
    output = bytearray()
    while chunk := handle.read(min(1024 * 1024, MAX_OBJECT_BYTES - len(output) + 1)):
        output.extend(chunk)
        ensure(len(output) <= MAX_OBJECT_BYTES, "tracking object exceeds the byte limit", TrackingSizeLimitError)
    return bytes(output)


@tp.runtime_checkable
class TrackingStore(tp.Protocol):
    """Minimal append-only object store used for run tracking."""

    @property
    def root(self) -> str: ...
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def list(self, prefix: str = "") -> list[str]: ...


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """Return a normalized relative POSIX key, refusing anything that escapes the root."""
    ensure(isinstance(key, str), "store key must be a string")
    if key == "" and allow_empty:
        return ""
    stripped = key.rstrip("/")
    parts = stripped.split("/")
    ok = stripped and stripped[0] != "/" and "\\" not in stripped and "\x00" not in stripped
    ensure(bool(ok) and not any(p in {"", ".", ".."} for p in parts), f"invalid store key {key!r}")
    return str(PurePosixPath(*parts))


class LocalTrackingStore:
    """A directory-backed store (``file://`` URIs and plain paths)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._directory = Path(directory).expanduser().resolve()

    @property
    def root(self) -> str:
        return self._directory.as_uri()

    @property
    def directory(self) -> Path:
        return self._directory

    @contextmanager
    def _parent(self, parts: list[str], *, create: bool = False) -> tp.Iterator[int]:
        if create:
            self._directory.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self._directory, flags)
        try:
            for part in parts:
                if create:
                    with suppress(FileExistsError):
                        os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    @staticmethod
    def _read_at(parent: int, name: str) -> bytes:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as handle:
            is_reg = stat.S_ISREG(os.fstat(handle.fileno()).st_mode)
            ensure(is_reg, "tracking object is not a regular file", TrackingStoreError)
            return _read_bounded(handle)

    def put(self, key: str, data: bytes) -> None:
        """Atomically publish an immutable object relative to a no-follow parent fd."""
        parts = validate_key(key).split("/")
        try:
            with self._parent(parts[:-1], create=True) as parent:
                tmp = f".tmp-{secrets.token_hex(12)}"
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                    try:
                        os.link(tmp, parts[-1], src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                    except FileExistsError:
                        same = self._read_at(parent, parts[-1]) == data
                        ensure(same, "tracking object conflict", SegmentConflictError)
                finally:
                    os.unlink(tmp, dir_fd=parent)
        except TrackingStoreError:
            raise
        except OSError:
            raise TrackingStoreError("could not write tracking object (symlinks are not allowed)") from None

    def get(self, key: str) -> bytes:
        """Read a regular object, refusing symlinks in any component of its key."""
        parts = validate_key(key).split("/")
        try:
            with self._parent(parts[:-1]) as parent:
                return self._read_at(parent, parts[-1])
        except FileNotFoundError:
            raise
        except OSError:
            raise TrackingStoreError("could not read tracking object (symlinks are not allowed)") from None

    def list(self, prefix: str = "") -> list[str]:
        """List regular files without following symlinks, skipping temporary files."""
        norm = validate_key(prefix, allow_empty=True)
        keys = []

        def walk(parent: int, rel: str) -> None:
            with os.scandir(parent) as entries:
                for entry in entries:
                    if entry.name.startswith(".tmp-"):
                        continue
                    key = f"{rel}/{entry.name}" if rel else entry.name
                    if entry.is_file(follow_symlinks=False):
                        keys.append(key)
                    elif entry.is_dir(follow_symlinks=False):
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                        try:
                            walk(child, key)
                        finally:
                            os.close(child)

        try:
            with self._parent(norm.split("/") if norm else []) as parent:
                walk(parent, norm)
        except FileNotFoundError:
            return []
        except OSError:
            raise TrackingStoreError("could not list tracking objects (symlinks are not allowed)") from None
        return sorted(keys)


def _local_path(uri: str, *, strict: bool = False) -> str | None:
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        if parsed.netloc not in {"", "localhost"}:
            ensure(not strict, "file:// tracking URIs must be local")
            return None
        return unquote(parsed.path)
    return uri if "://" not in uri else None


def store_for_uri(uri: str) -> TrackingStore:
    """Return the store for ``uri``: ``gs://bucket/prefix``, ``file://`` or a local path."""
    ensure(isinstance(uri, str) and bool(val := uri.strip()), "tracking store URI must be a non-empty string")
    if val.startswith("gs://"):
        from eyvan.track._gcs import GcsTrackingStore

        return GcsTrackingStore(val)
    if (path := _local_path(val, strict=True)) is not None:
        return LocalTrackingStore(path)
    raise ValueError("unsupported tracking store URI scheme; use gs://, file:// or a path")


def join_uri(root: str, *parts: str) -> str:
    """Join validated key segments onto a store URI or path without doubling slashes."""
    suffix = "/".join(validate_key(p) for p in parts if p)
    return f"{root.rstrip('/')}/{suffix}" if suffix else root


def _is_root_seg(seg: str) -> bool:
    return (low := seg.lower()) in _STORE_ROOTS or low.endswith(("-tracking", "_tracking"))


def _is_scope_id(seg: str) -> bool:
    return bool(seg and seg not in {".", ".."} and _SCOPE_ID_RE.fullmatch(seg))


def _san_scope(val: str | None) -> str:
    if not isinstance(val, str) or not (c := val.strip()):
        return "default"
    if _is_scope_id(c):
        return c
    slug = _SCOPE_UNSAFE_RE.sub("-", c).strip("-._")[:128]
    return slug if _is_scope_id(slug) else "default"


def _canon_uri(uri: str) -> str:
    if not (c := uri.strip()) or c.startswith("gs://"):
        return c.rstrip("/")
    if (path := _local_path(c)) is not None:
        with suppress(OSError, RuntimeError):
            return Path(path).expanduser().resolve().as_uri()
    return c.rstrip("/")


def collect_known_store_roots(
    *, env: tp.Mapping[str, str] | None = None, default_local_store: str | None = None, storage: tp.Any | None = None
) -> tuple[str, ...]:
    """Collect locally configured tracking store roots without network or gcloud I/O."""
    cands: list[object] = [(os.environ if env is None else env).get("EYVAN_TRACKING_STORE_URI"), default_local_store]
    if storage is not None:
        with suppress(Exception):
            cands.append(
                getattr(getattr(storage.StorageConfigStore().load_if_exists(), "monitoring", None), "uri", None)
            )
        with suppress(Exception):
            cands.append(storage.read_local_tracker_store_uri())
    return tuple(dict.fromkeys(v.strip() for v in cands if isinstance(v, str) and v.strip()))


def scope_tracking_uri(
    uri: str, *, project: str | None = None, org: str = "default", known_store_roots: tp.Iterable[str] = ()
) -> str:
    """Append ``/<org>/<project>`` when ``uri`` points at a bare tracking store root."""
    cleaned = uri.strip()
    if not cleaned or ("://" in cleaned and not cleaned.startswith(("gs://", "file://"))):
        return cleaned
    n_org = _san_scope(org)
    n_proj = _san_scope(project)
    ukey = _canon_uri(cleaned)
    for raw_root in known_store_roots:
        if isinstance(raw_root, str) and (rkey := _canon_uri(raw_root)):
            if ukey == rkey:
                return join_uri(cleaned, n_org, n_proj)
            if ukey.startswith(pref := rkey + "/"):
                tail = [p for p in ukey[len(pref) :].split("/") if p]
                if len(tail) == 2 and _is_scope_id(tail[0]) and _is_scope_id(tail[1]):
                    return cleaned.rstrip("/")
    if not cleaned.startswith("gs://"):
        return cleaned
    stripped = cleaned.rstrip("/")
    parts = [p for p in stripped[5:].split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        return cleaned
    pref = parts[1:]
    if len(pref) < 2:
        return join_uri(stripped, n_org, n_proj)
    has_scope = len(pref) >= 3 and _is_root_seg(pref[-3]) and _is_scope_id(pref[-2])
    already = (pref[-2], pref[-1]) == (n_org, n_proj) or (
        has_scope and not _is_root_seg(pref[-2]) and _is_scope_id(pref[-1])
    )
    return stripped if already else (join_uri(stripped, n_org, n_proj) if _is_root_seg(pref[-1]) else stripped)
