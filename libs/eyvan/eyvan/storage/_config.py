# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persistent owner-only configuration store for ``~/.eyvan/storage.json``."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
import threading
import typing as tp
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from eyvan._internal.owner_only_store import atomic_write_text
from eyvan._internal.workspace import create_private_directory
from eyvan.storage import _naming

DEFAULT_STORAGE_CONFIG_PATH = Path("~/.eyvan/storage.json")
STORAGE_CONFIG_SCHEMA = "eyvan.storage-config"
STORAGE_CONFIG_VERSION = 1
_MAX_CONFIG_BYTES = 256 * 1024
_PATCH_LOCKS = threading.local()


class StorageError(RuntimeError):
    """Base error for ``eyvan.storage`` operations."""


class StorageConfigError(StorageError, ValueError):
    """Raised when ``~/.eyvan/storage.json`` is malformed, unsafe, or cannot be written."""


class StorageConfigTooLargeError(StorageConfigError):
    """A proposed update would exceed the storage config reader's size limit."""


class StorageNotConfiguredError(StorageError):
    """Raised when required storage is absent and creation was disabled."""


class StorageConsentRequiredError(StorageError):
    """Raised when creating a bucket requires explicit user consent or ``create=True``."""


class BucketNameConflictError(StorageError):
    """Raised when a candidate GCS bucket name is unavailable or owned by another project."""


class StorageAuthError(StorageError):
    """Raised when no valid GCP access token can be obtained (never exposes token data)."""


class StorageBackendError(StorageError):
    """Raised when a GCS JSON API call fails (never exposes credentials or raw bodies)."""


def _canonical_bucket_uri(uri: str, bucket: str, prefix: str, label: str) -> str:
    expected = f"gs://{bucket}/{prefix}" if prefix else f"gs://{bucket}"
    if _naming.parse_gcs_uri(uri or expected) != (bucket, prefix):
        raise StorageConfigError(f"{label} URI {uri!r} does not match canonical root {expected!r}")
    return expected


def _require_mapping(value: object, label: str) -> tp.Mapping[str, object]:
    if not isinstance(value, tp.Mapping):
        raise StorageConfigError(f"{label} must be a JSON object")
    return value


def _doc_str(doc: tp.Mapping[str, object], key: str, required: bool = True) -> str | None:
    value = doc.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise StorageConfigError(
            f"storage config field {key!r} must be a {'non-empty string' if required else 'string or null'}"
        )
    return value if required else (value.strip() or None)


def _read_regular_file_bounded(path: Path, max_bytes: int = _MAX_CONFIG_BYTES) -> bytes | None:
    """Read a regular non-symlink file up to ``max_bytes``; returns ``None`` if absent."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise StorageConfigError(f"storage config {path} must not be a symlink") from None
        raise StorageConfigError(f"could not open storage config {path}: {exc.strerror or exc}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise StorageConfigError(f"storage config {path} must be a regular file")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 4096):
            if (total := total + len(chunk)) > max_bytes:
                raise StorageConfigError(f"storage config {path} exceeds {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


@dataclass(frozen=True, slots=True)
class RegionalBucketConfig:
    """Persisted regional storage bucket mapping for one GCP region."""

    bucket: str
    location: str
    uri: str = ""

    def __post_init__(self) -> None:
        bucket = _naming.validate_bucket_name(self.bucket)
        location = _naming.validate_region(self.location)
        uri = _canonical_bucket_uri(self.uri, bucket, "", "regional bucket")
        for attr, val in (("bucket", bucket), ("location", location), ("uri", uri)):
            object.__setattr__(self, attr, val)

    def as_document(self) -> dict[str, object]:
        return {"bucket": self.bucket, "uri": self.uri, "location": self.location}

    @classmethod
    def from_document(
        cls, document: tp.Mapping[str, object], *, expected_region: str | None = None
    ) -> RegionalBucketConfig:
        doc = _require_mapping(document, "regional bucket entry")
        entry = cls(_doc_str(doc, "bucket") or "", _doc_str(doc, "location") or "", _doc_str(doc, "uri", False) or "")
        if expected_region is not None and entry.location != _naming.validate_region(expected_region):
            raise StorageConfigError(
                f"regional bucket key {expected_region!r} disagrees with entry location {entry.location!r}"
            )
        return entry


@dataclass(frozen=True, slots=True)
class MonitoringBucketConfig:
    """Persisted default monitoring bucket configuration for run tracking."""

    bucket: str
    location: str
    prefix: str = "tracking"
    uri: str = ""

    def __post_init__(self) -> None:
        bucket = _naming.validate_bucket_name(self.bucket)
        location = _naming.validate_location(self.location)
        prefix = _naming.validate_relative_path(self.prefix, allow_empty=True)
        uri = _canonical_bucket_uri(self.uri, bucket, prefix, "monitoring bucket")
        for attr, val in (("bucket", bucket), ("location", location), ("prefix", prefix), ("uri", uri)):
            object.__setattr__(self, attr, val)

    def tracking_uri(self, org: str = "default", project: str = "default") -> str:
        """Return ``gs://<bucket>/<prefix>/<org>/<project>``."""
        return _naming.join_storage_path(
            self.uri,
            _naming.validate_scope_segment(org, field_name="org"),
            _naming.validate_scope_segment(project, field_name="project"),
        )

    def as_document(self) -> dict[str, object]:
        return {"bucket": self.bucket, "uri": self.uri, "location": self.location, "prefix": self.prefix}

    @classmethod
    def from_document(cls, document: tp.Mapping[str, object]) -> MonitoringBucketConfig:
        doc = _require_mapping(document, "monitoring bucket config")
        if not isinstance(raw_prefix := doc.get("prefix", "tracking"), str):
            raise StorageConfigError("monitoring prefix must be a string")
        return cls(
            _doc_str(doc, "bucket") or "", _doc_str(doc, "location") or "", raw_prefix, _doc_str(doc, "uri", False) or ""
        )


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Top-level persisted Eyvan storage configuration (``~/.eyvan/storage.json``)."""

    project: str | None = None
    monitoring: MonitoringBucketConfig | None = None
    regional: tp.Mapping[str, RegionalBucketConfig] = field(default_factory=dict)
    auto_create: bool = False
    version: int = STORAGE_CONFIG_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version != STORAGE_CONFIG_VERSION:
            raise StorageConfigError(f"storage config version must be {STORAGE_CONFIG_VERSION}")
        if not isinstance(self.auto_create, bool):
            raise StorageConfigError("storage config auto_create must be a boolean")
        if self.monitoring is not None and not isinstance(self.monitoring, MonitoringBucketConfig):
            raise StorageConfigError("monitoring must be a MonitoringBucketConfig or None")
        object.__setattr__(
            self, "project", _naming.validate_project_id(self.project) if self.project is not None else None
        )
        normalized: dict[str, RegionalBucketConfig] = {}
        for region_key, entry in self.regional.items():
            norm_region = _naming.validate_region(region_key)
            if not isinstance(entry, RegionalBucketConfig):
                raise StorageConfigError(f"regional entry for {region_key!r} must be a RegionalBucketConfig")
            if entry.location != norm_region:
                raise StorageConfigError(
                    f"regional key {norm_region!r} does not match bucket location {entry.location!r}"
                )
            normalized[norm_region] = entry
        object.__setattr__(self, "regional", dict(sorted(normalized.items())))

    def _with(self, project: str | None, auto_create: bool | None, **updates: tp.Any) -> StorageConfig:
        return replace(
            self,
            project=self.project if project is None else project,
            auto_create=self.auto_create if auto_create is None else auto_create,
            **updates,
        )

    def with_regional(
        self, entry: RegionalBucketConfig, *, project: str | None = None, auto_create: bool | None = None
    ) -> StorageConfig:
        return self._with(project, auto_create, regional={**self.regional, entry.location: entry})

    def without_regional(
        self, region: str, *, project: str | None = None, auto_create: bool | None = None
    ) -> StorageConfig:
        norm_region = _naming.validate_region(region)
        remaining = {k: v for k, v in self.regional.items() if k != norm_region}
        return self._with(project, auto_create, regional=remaining)

    def with_monitoring(
        self, entry: MonitoringBucketConfig | None, *, project: str | None = None, auto_create: bool | None = None
    ) -> StorageConfig:
        return self._with(project, auto_create, monitoring=entry)

    def as_document(self) -> dict[str, object]:
        return {
            "schema": STORAGE_CONFIG_SCHEMA,
            "version": self.version,
            "project": self.project,
            "auto_create": self.auto_create,
            "monitoring": None if self.monitoring is None else self.monitoring.as_document(),
            "regional": {region: entry.as_document() for region, entry in sorted(self.regional.items())},
        }

    @classmethod
    def from_document(cls, document: tp.Mapping[str, object]) -> StorageConfig:
        doc = _require_mapping(document, "storage config document")
        if (schema := doc.get("schema", STORAGE_CONFIG_SCHEMA)) != STORAGE_CONFIG_SCHEMA:
            raise StorageConfigError(f"unsupported storage config schema {schema!r}")
        raw_mon = doc.get("monitoring")
        mon = None if raw_mon is None else MonitoringBucketConfig.from_document(raw_mon)  # type: ignore[arg-type]
        regional: dict[str, RegionalBucketConfig] = {}
        for region_key, raw_entry in _require_mapping(doc.get("regional", {}), "storage config regional").items():
            if not isinstance(region_key, str):
                raise StorageConfigError("storage config regional keys must be strings")
            entry = RegionalBucketConfig.from_document(raw_entry, expected_region=region_key)  # type: ignore[arg-type]
            regional[entry.location] = entry
        proj = _doc_str(doc, "project", False)
        auto = doc.get("auto_create", False)
        ver = doc.get("version", STORAGE_CONFIG_VERSION)
        return cls(proj, mon, regional, auto, ver)  # type: ignore[arg-type]


class StorageConfigStore:
    """Read and atomically persist ``~/.eyvan/storage.json`` with ``0o600`` mode."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._explicit_path = Path(path).expanduser() if path is not None else None

    @property
    def path(self) -> Path:
        return self._explicit_path if self._explicit_path is not None else DEFAULT_STORAGE_CONFIG_PATH.expanduser()

    @contextmanager
    def patch_lock(self) -> tp.Iterator[None]:
        """Serialize patches across threads and processes, including nested API updates."""
        # Lock a stable sibling: atomic replacement changes the config inode.
        path = self.path.absolute()
        held: set[Path] = getattr(_PATCH_LOCKS, "held", set())
        if path in held:
            yield
            return
        try:
            create_private_directory(path.parent)
            fd = os.open(path.with_name(path.name + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            raise StorageConfigError(f"could not open storage config lock for {path}: {exc}") from None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise StorageConfigError("storage config lock must be a regular file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError as exc:
                raise StorageConfigError(f"could not lock storage config {path}: {exc}") from None
            _PATCH_LOCKS.held = held
            held.add(path)
            try:
                yield
            finally:
                held.remove(path)
        finally:
            os.close(fd)

    def load_if_exists(self) -> StorageConfig | None:
        target = self.path
        if (payload := _read_regular_file_bounded(target, _MAX_CONFIG_BYTES)) is None:
            return None
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StorageConfigError(f"could not parse storage config {target}: {exc}") from None
        return StorageConfig.from_document(_require_mapping(decoded, f"storage config {target}"))

    def load(self) -> StorageConfig:
        return self.load_if_exists() or StorageConfig()

    def save(self, config: StorageConfig) -> Path:
        """Atomically persist ``config`` with owner-only ``0o600`` permissions."""
        if not isinstance(config, StorageConfig):
            raise StorageConfigError("save() requires a StorageConfig instance")
        target = self.path
        if target.is_symlink():
            raise StorageConfigError(f"storage config {target} must not be a symlink")
        text = json.dumps(config.as_document(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        if len(text.encode("utf-8")) > _MAX_CONFIG_BYTES:
            raise StorageConfigTooLargeError(f"updated storage config exceeds {_MAX_CONFIG_BYTES} bytes")
        try:
            atomic_write_text(target, text, mode=0o600, private_parent=True)
        except OSError as exc:
            raise StorageConfigError(f"could not save storage config {target}: {exc}") from None
        with suppress(OSError):
            dir_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        return target
