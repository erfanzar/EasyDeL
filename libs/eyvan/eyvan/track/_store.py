# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Object-store access shared by the in-job tracking writer and the tracker.

The store is the source of truth: a writer only ever *creates* immutable
segments, and a reader lists and fetches them. Two operations make that safe
without coordination:

* ``put`` is create-if-absent. Re-putting identical bytes (a replay from the
  spill directory after an ambiguous upload) succeeds; putting *different*
  bytes under an existing key is refused, because a segment name is only ever
  used for one payload.
* ``list`` is recursive and returns keys relative to the store root, sorted.

Standard library only: this module is imported inside training jobs.
"""

from __future__ import annotations

import os
import re
import secrets
import stat
import typing as tp
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse


class TrackingStoreError(RuntimeError):
    """A store operation failed for a reason other than a missing key."""


class SegmentConflictError(TrackingStoreError):
    """A key already exists with different content; segments are immutable."""


class TrackingSizeLimitError(TrackingStoreError):
    """An object or HTTP response exceeds the bounded store-read budget."""


#: Store reads, including GCS HTTP bodies, stop after 256 MiB. Normal blobs are
#: capped by the writer at 64 MiB; gzip expansion is bounded separately by the
#: format decoder. Read in chunks so an absent/misleading length cannot bypass it.
MAX_OBJECT_BYTES = 256 * 1024 * 1024


def _read_bounded(handle: tp.BinaryIO) -> bytes:
    output = bytearray()
    while chunk := handle.read(min(1024 * 1024, MAX_OBJECT_BYTES - len(output) + 1)):
        output.extend(chunk)
        if len(output) > MAX_OBJECT_BYTES:
            raise TrackingSizeLimitError("tracking object exceeds the byte limit")
    return bytes(output)


@tp.runtime_checkable
class TrackingStore(tp.Protocol):
    """Minimal append-only object store used for run tracking."""

    @property
    def root(self) -> str:
        """Return the canonical URI of this store's root."""

        ...

    def put(self, key: str, data: bytes) -> None:
        """Create ``key`` with ``data``; idempotent for identical bytes.

        Raises:
            SegmentConflictError: If ``key`` exists with different bytes.
            TrackingStoreError: On any other storage failure.
        """

        ...

    def get(self, key: str) -> bytes:
        """Return the bytes stored at ``key``.

        Raises:
            FileNotFoundError: If ``key`` does not exist.
            TrackingStoreError: On any other storage failure.
        """

        ...

    def list(self, prefix: str = "") -> list[str]:
        """Return every key under ``prefix`` (recursive), sorted, relative to the root."""

        ...


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """Return a normalized relative POSIX key, refusing anything that escapes the root."""

    if not isinstance(key, str):
        raise ValueError("store key must be a string")
    if key == "" and allow_empty:
        return ""
    stripped = key.rstrip("/")
    parts = stripped.split("/")
    if (
        not stripped
        or stripped.startswith("/")
        or "\\" in stripped
        or any(part in {"", ".", ".."} for part in parts)
        or "\x00" in stripped
    ):
        raise ValueError(f"invalid store key {key!r}")
    return str(PurePosixPath(*parts))


class LocalTrackingStore:
    """A directory-backed store (``file://`` URIs and plain paths)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._directory = Path(directory).expanduser().resolve()

    @property
    def root(self) -> str:
        """Return the ``file://`` URI of the store root."""

        return self._directory.as_uri()

    @property
    def directory(self) -> Path:
        """Return the resolved local directory backing this store."""

        return self._directory

    @contextmanager
    def _parent(self, parts: list[str], *, create: bool = False) -> tp.Iterator[int]:
        """Open each directory without following links, keeping its descriptor pinned."""

        if create:
            self._directory.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open(self._directory, flags)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                child = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            yield descriptor
        finally:
            os.close(descriptor)

    @staticmethod
    def _read_at(parent: int, name: str) -> bytes:
        """Read a regular leaf without following links or blocking on a FIFO."""

        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise TrackingStoreError("tracking object is not a regular file")
            return _read_bounded(handle)

    def put(self, key: str, data: bytes) -> None:
        """Atomically publish an immutable object relative to a no-follow parent fd."""

        parts = validate_key(key).split("/")
        try:
            with self._parent(parts[:-1], create=True) as parent:
                temp_name = f".tmp-{secrets.token_hex(12)}"
                descriptor = os.open(
                    temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent
                )
                try:
                    with os.fdopen(descriptor, "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                    try:
                        os.link(temp_name, parts[-1], src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                    except FileExistsError:
                        if self._read_at(parent, parts[-1]) != data:
                            raise SegmentConflictError("tracking object already exists with different content") from None
                finally:
                    os.unlink(temp_name, dir_fd=parent)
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

        normalized = validate_key(prefix, allow_empty=True)
        keys: list[str] = []

        def walk(parent: int, relative: str) -> None:
            with os.scandir(parent) as entries:
                for entry in entries:
                    if entry.name.startswith(".tmp-"):
                        continue
                    key = f"{relative}/{entry.name}" if relative else entry.name
                    if entry.is_file(follow_symlinks=False):
                        keys.append(key)
                    elif entry.is_dir(follow_symlinks=False):
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                        try:
                            walk(child, key)
                        finally:
                            os.close(child)

        try:
            with self._parent(normalized.split("/") if normalized else []) as parent:
                walk(parent, normalized)
        except FileNotFoundError:
            return []
        except OSError:
            raise TrackingStoreError("could not list tracking objects (symlinks are not allowed)") from None
        return sorted(keys)


def store_for_uri(uri: str) -> TrackingStore:
    """Return the store for ``uri``: ``gs://bucket/prefix``, ``file://`` or a local path."""

    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("tracking store URI must be a non-empty string")
    value = uri.strip()
    if value.startswith("gs://"):
        from eyvan.track._gcs import GcsTrackingStore

        return GcsTrackingStore(value)
    if value.startswith("file://"):
        parsed = urlparse(value)
        if parsed.netloc not in {"", "localhost"}:
            raise ValueError("file:// tracking URIs must be local")
        return LocalTrackingStore(unquote(parsed.path))
    if "://" in value:
        raise ValueError("unsupported tracking store URI scheme; use gs://, file:// or a path")
    return LocalTrackingStore(value)


def join_uri(root: str, *parts: str) -> str:
    """Join validated key segments onto a store URI or path without doubling slashes."""

    suffix = "/".join(validate_key(part) for part in parts if part)
    if not suffix:
        return root
    return f"{root.rstrip('/')}/{suffix}"


_STORE_ROOT_SEGMENTS = frozenset({"tracking", "eyvan-tracking", "eyvan_tracking", "run-tracking", "run_tracking"})
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SCOPE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _is_store_root_segment(segment: str) -> bool:
    lower = segment.lower()
    return lower in _STORE_ROOT_SEGMENTS or lower.endswith(("-tracking", "_tracking"))


def _is_valid_scope_id(segment: str) -> bool:
    return bool(segment and segment not in {".", ".."} and _SCOPE_ID_RE.fullmatch(segment))


def _sanitize_scope_id(value: str | None, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = value.strip()
    if _is_valid_scope_id(cleaned):
        return cleaned
    slug = _SCOPE_UNSAFE_RE.sub("-", cleaned).strip("-._")[:128]
    return slug if _is_valid_scope_id(slug) else fallback


def _canonical_uri_key(uri: str) -> str:
    cleaned = uri.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("gs://"):
        return cleaned.rstrip("/")
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        if parsed.netloc in {"", "localhost"}:
            try:
                return Path(unquote(parsed.path)).expanduser().resolve().as_uri()
            except (OSError, RuntimeError):
                return cleaned.rstrip("/")
        return cleaned.rstrip("/")
    if "://" in cleaned:
        return cleaned.rstrip("/")
    try:
        return Path(cleaned).expanduser().resolve().as_uri()
    except (OSError, RuntimeError):
        return cleaned.rstrip("/")


def collect_known_store_roots(
    *,
    env: tp.Mapping[str, str] | None = None,
    default_local_store: str | None = None,
    storage: tp.Any | None = None,
) -> tuple[str, ...]:
    """Collect locally configured tracking store roots without network or gcloud I/O."""

    roots: list[str] = []
    src = os.environ if env is None else env
    env_store = (src.get("EYVAN_TRACKING_STORE_URI") or "").strip()
    if env_store:
        roots.append(env_store)
    if isinstance(default_local_store, str) and default_local_store.strip():
        roots.append(default_local_store.strip())
    if storage is not None:
        config_store_cls = getattr(storage, "StorageConfigStore", None)
        if callable(config_store_cls):
            try:
                cfg = config_store_cls().load_if_exists()
                monitoring = getattr(cfg, "monitoring", None)
                mon_uri = getattr(monitoring, "uri", None)
                if isinstance(mon_uri, str) and mon_uri.strip():
                    roots.append(mon_uri.strip())
            except Exception:
                pass
        read_local = getattr(storage, "read_local_tracker_store_uri", None)
        if callable(read_local):
            try:
                local_uri = read_local()
                if isinstance(local_uri, str) and local_uri.strip():
                    roots.append(local_uri.strip())
            except Exception:
                pass
    return tuple(dict.fromkeys(roots))


def scope_tracking_uri(
    uri: str,
    *,
    project: str | None = None,
    org: str = "default",
    known_store_roots: tp.Iterable[str] = (),
) -> str:
    """Append ``/<org>/<project>`` when ``uri`` points at a bare tracking store root.

    ``eyvan-tracker`` indexes 5-part keys ``<org>/<project>/<run>/<stream>/<file>``
    relative to the store root. Callers frequently pass the store root displayed by
    ``eyvan runs health``, ``eyvan track up --store``, or ``~/.eyvan/storage.json``
    (for example ``gs://bucket/easydel/eyvan-tracking``); writing directly under
    that bare root would emit 3-part keys that the tracker silently ignores.

    Uses strictly positive bare-root detection — matching configured store roots
    (``known_store_roots``), bare GCS bucket/1-segment prefixes, or GCS prefixes
    ending in a tracking-root segment (``tracking``, ``*[-_]tracking``) when not
    already preceded by ``<store-root>/<org>/``. Pre-scoped URIs (including
    control-plane ``EYVAN_TRACKING_URI`` and custom-org bucket roots) and arbitrary
    local directories are returned unchanged, keeping normalization idempotent.
    """

    cleaned = uri.strip()
    if not cleaned:
        return cleaned
    if "://" in cleaned and not cleaned.startswith(("gs://", "file://")):
        return cleaned

    norm_org = _sanitize_scope_id(org, fallback="default")
    has_project = isinstance(project, str) and bool(project.strip())
    norm_project = _sanitize_scope_id(project, fallback="default") if has_project else "default"

    # 1. Known configured store roots (local or GCS): exact match -> scope; 2-segment child -> already scoped.
    uri_key = _canonical_uri_key(cleaned)
    for raw_root in known_store_roots:
        if not isinstance(raw_root, str) or not raw_root.strip():
            continue
        root_key = _canonical_uri_key(raw_root)
        if not root_key:
            continue
        if uri_key == root_key:
            return join_uri(cleaned, norm_org, norm_project)
        prefix = root_key + "/"
        if uri_key.startswith(prefix):
            tail = [part for part in uri_key[len(prefix) :].split("/") if part]
            if len(tail) == 2 and _is_valid_scope_id(tail[0]) and _is_valid_scope_id(tail[1]):
                return cleaned.rstrip("/")

    # 2. Local paths / file:// URIs not matching a configured store root keep their exact directory contract.
    if not cleaned.startswith("gs://"):
        return cleaned

    stripped = cleaned.rstrip("/")
    rest = stripped[len("gs://") :]
    if not rest:
        return cleaned
    parts = [part for part in rest.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        return cleaned
    prefix_parts = parts[1:]

    # 3a. Bare bucket or single-segment prefix cannot contain <org>/<project>.
    if len(prefix_parts) < 2:
        return join_uri(stripped, norm_org, norm_project)

    # 3b. Already ends with /<org>/<project>.
    if prefix_parts[-2] == norm_org and prefix_parts[-1] == norm_project:
        return stripped

    # 3c. Already has <store-root-segment>/<valid-org>/<valid-project> (checked before 3d so
    #     project names ending in -tracking/_tracking under a tracking root are preserved).
    if (
        len(prefix_parts) >= 3
        and _is_store_root_segment(prefix_parts[-3])
        and _is_valid_scope_id(prefix_parts[-2])
        and not _is_store_root_segment(prefix_parts[-2])
        and _is_valid_scope_id(prefix_parts[-1])
    ):
        return stripped

    # 3d. Ends with a tracking store root segment (e.g. gs://bucket/easydel/eyvan-tracking).
    if _is_store_root_segment(prefix_parts[-1]):
        return join_uri(stripped, norm_org, norm_project)

    # 3e. All other >=2-segment non-tracking-root GCS paths are treated as already scoped.
    return stripped


__all__ = (
    "MAX_OBJECT_BYTES",
    "LocalTrackingStore",
    "SegmentConflictError",
    "TrackingSizeLimitError",
    "TrackingStore",
    "TrackingStoreError",
    "collect_known_store_roots",
    "join_uri",
    "scope_tracking_uri",
    "store_for_uri",
    "validate_key",
)
