# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed callable, workspace, log, and result artifacts with scoped authorization."""

from __future__ import annotations

import atexit
import base64
import contextlib
import errno
import fcntl
import hashlib
import heapq
import hmac
import inspect
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG, S_IWGRP, S_IWOTH
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import url2pathname

import httpx

from eyvan._internal.compat import StrEnum
from eyvan._internal.subprocess_env import provider_cli_env
from eyvan._internal.workspace import create_private_directory
from eyvan.artifacts._capability_tokens import (
    InvalidCapabilityToken,
    KeyringTokenSigner,
    constant_time_text_equal,
    require_int,
)
from eyvan.identity.rotation import CapabilityKeyring

_CALLABLE_ID = re.compile(r"^[0-9a-f]{64}$")
_RESULT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
LOG_CHUNK_SEQUENCE_DIGITS = 6
LOG_CHUNK_MAX_SEQUENCE = 10**LOG_CHUNK_SEQUENCE_DIGITS - 1
_LOG_CHUNK_SEQUENCE = re.compile(rf"^[0-9]{{{LOG_CHUNK_SEQUENCE_DIGITS}}}$")
_TOKEN_VERSION = "v1"

MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE = 1000
_GCS_JSON_API_ROOT = "https://storage.googleapis.com/storage/v1"
_GCS_UPLOAD_API_ROOT = "https://storage.googleapis.com/upload/storage/v1"
_GCS_TIMEOUT_S = 30.0
_GCS_ACCESS_TOKEN_REUSE_SECONDS = 300.0
_GCS_METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
_MAX_GCS_TOKEN_BYTES = 16 * 1024
_MAX_GCS_BODY_BYTES = 2 * 1024 * 1024
_STREAM_CHUNK_BYTES = 1024 * 1024
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_CLOEXEC", 0)
_EOPNOTSUPP = getattr(errno, "EOPNOTSUPP", errno.EINVAL)
_UNSAFE_ERRNOS = frozenset({errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.ENODEV, _EOPNOTSUPP})


class ManagedArtifactKind(StrEnum):
    """Kinds addressable through the managed artifact service."""

    CALLABLES = "callables"
    RESULTS = "results"
    WORKSPACES = "workspaces"
    LOGS = "logs"


CONTENT_ADDRESSED_KINDS = frozenset({ManagedArtifactKind.CALLABLES, ManagedArtifactKind.WORKSPACES})
_OBJECT_EXTENSIONS = dict(zip(ManagedArtifactKind, (".pkl", ".result", ".tar.gz", ".jsonl"), strict=True))


class ArtifactAction(StrEnum):
    """Operations authorized by a managed artifact transfer token."""

    READ = "read"
    WRITE = "write"


class ManagedArtifactDeleteStatus(StrEnum):
    """Conclusive outcomes of one conditional physical deletion."""

    DELETED = "deleted"
    ABSENT = "absent"
    VERSION_MISMATCH = "version_mismatch"


class InvalidManagedArtifactURI(ValueError):
    """Raised when a managed artifact URI is malformed or unsafe."""


class _MetadataError(RuntimeError):
    def __init__(self, message: str, *, current_metadata: ManagedArtifactObjectMetadata | None = None) -> None:
        super().__init__(message)
        self.current_metadata = current_metadata


class ManagedArtifactConflictError(_MetadataError):
    """Raised when an immutable managed object already has different bytes."""


class ManagedArtifactVersionMismatchError(_MetadataError):
    """Raised when an exact-version read observes a different live object."""


class ManagedArtifactInventoryError(RuntimeError):
    """Raised when physical inventory cannot be observed conclusively."""


class ManagedArtifactOperationInconclusiveError(RuntimeError):
    """Raised when a provider operation cannot be classified safely."""


class ManagedArtifactWriteInconclusiveError(ManagedArtifactOperationInconclusiveError):
    """Raised when a conditional physical write has no conclusive outcome."""


class ManagedArtifactDeleteInconclusiveError(ManagedArtifactOperationInconclusiveError):
    """Raised when a conditional physical delete has no conclusive outcome."""


class InvalidArtifactToken(ValueError):
    """Raised when a managed artifact transfer token is invalid."""


class ExpiredArtifactToken(InvalidArtifactToken):
    """Raised when a validly signed managed artifact token has expired."""


class _GCSInventoryResponseTooLarge(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ManagedArtifactRef:
    """Canonical logical reference to one managed artifact."""

    kind: ManagedArtifactKind
    object_id: str

    @property
    def uri(self) -> str:
        return f"eyvan://{self.kind.value}/{self.object_id}"


@dataclass(frozen=True, slots=True)
class ArtifactTokenClaims:
    """Verified scope carried by a managed artifact transfer token."""

    action: ArtifactAction
    artifact: ManagedArtifactRef
    org_id: str
    project_id: str
    issued_at: int
    expires_at: int | None
    workload_id: str | None = None


class ManagedArtifactStore(tp.Protocol):
    """Tenant-scoped storage boundary for managed callable and result bytes."""

    def put(self, uri: str, payload: bytes, *, org_id: str, project_id: str) -> str: ...
    def get(self, uri: str, *, org_id: str, project_id: str) -> bytes: ...
    def exists(self, uri: str, *, org_id: str, project_id: str) -> bool: ...
    def delete(self, uri: str, *, org_id: str, project_id: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class ManagedArtifactObjectMetadata:
    """Authoritative metadata captured from one physical object observation."""

    uri: str
    size_bytes: int
    object_version: str
    sha256: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        parse_managed_uri(self.uri)
        require_int(self.size_bytes, "managed artifact inventory size must be non-negative", minimum=0)
        if not isinstance(self.object_version, str) or not self.object_version.strip():
            raise ValueError("managed artifact inventory object version must not be blank")
        if self.sha256 is not None and (not isinstance(self.sha256, str) or not _CALLABLE_ID.fullmatch(self.sha256)):
            raise ValueError("managed artifact observed digest must be a lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class ManagedArtifactWrite:
    """Outcome of an immutable write and its exact physical object version."""

    metadata: ManagedArtifactObjectMetadata
    created: bool | None

    def __post_init__(self) -> None:
        if self.created is not None and not isinstance(self.created, bool):
            raise TypeError("managed artifact write created must be a boolean or None")
        if self.metadata.sha256 is None:
            raise ValueError("managed artifact writes require a backend-observed SHA-256")


@dataclass(frozen=True, slots=True)
class ManagedArtifactRead:
    """Bytes read from exactly the physical version in ``metadata``."""

    payload: bytes
    metadata: ManagedArtifactObjectMetadata

    @staticmethod
    def _validate(payload: bytes, meta: ManagedArtifactObjectMetadata, *, check_hash: bool = False) -> None:
        _require(isinstance(payload, bytes), TypeError, "managed artifact read payload must be bytes")
        if len(payload) != meta.size_bytes:
            raise ValueError("managed artifact read payload size does not match its metadata")
        ok = meta.sha256 is not None and (not check_hash or hmac.compare_digest(_sha256_hex(payload), meta.sha256))
        _require(ok, ValueError, "managed artifact read digest does not match its metadata")

    def __post_init__(self) -> None:
        self._validate(self.payload, self.metadata, check_hash=True)

    @classmethod
    def _from_verified(cls, payload: bytes, meta: ManagedArtifactObjectMetadata) -> ManagedArtifactRead:
        cls._validate(payload, meta)
        inst = object.__new__(cls)
        object.__setattr__(inst, "payload", payload)
        object.__setattr__(inst, "metadata", meta)
        return inst


@dataclass(frozen=True, slots=True)
class ManagedArtifactDeleteResult:
    """Outcome of deleting one exact physical object version."""

    status: ManagedArtifactDeleteStatus
    current_metadata: ManagedArtifactObjectMetadata | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ManagedArtifactDeleteStatus):
            raise TypeError("managed artifact delete status must be a ManagedArtifactDeleteStatus")
        mismatch = self.status is ManagedArtifactDeleteStatus.VERSION_MISMATCH
        if mismatch != (self.current_metadata is not None):
            msg = "version mismatch deletion results require current metadata"
            raise ValueError(msg if mismatch else "only version mismatch deletion results may include current metadata")


@dataclass(frozen=True, slots=True)
class ManagedArtifactInventoryPage:
    """One bounded page from exactly one known tenant prefix."""

    objects: tuple[ManagedArtifactObjectMetadata, ...]
    next_cursor: str | None = None

    def __post_init__(self) -> None:
        if self.next_cursor is not None and not self.next_cursor.strip():
            raise ValueError("managed artifact inventory cursor must not be blank")


@tp.runtime_checkable
class ManagedArtifactVersionedStore(ManagedArtifactStore, tp.Protocol):
    """Physical store seam with exact versions and conditional deletion."""

    def put_versioned(self, uri: str, payload: bytes, *, org_id: str, project_id: str) -> ManagedArtifactWrite: ...
    def get_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str | None = None
    ) -> ManagedArtifactRead: ...
    def delete_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str
    ) -> ManagedArtifactDeleteResult: ...


@tp.runtime_checkable
class ManagedArtifactInventoryStore(ManagedArtifactStore, tp.Protocol):
    """Scope-explicit bounded physical inventory seam."""

    def list_scope(
        self, *, org_id: str, project_id: str, cursor: str | None = None, limit: int = 1000
    ) -> ManagedArtifactInventoryPage: ...
    def stat(self, uri: str, *, org_id: str, project_id: str) -> ManagedArtifactObjectMetadata | None: ...


class CommandRunner(tp.Protocol):
    """Injectable subprocess boundary used by the GCS byte-transfer backend."""

    def __call__(
        self, args: tp.Sequence[str], *, check: bool, capture_output: bool, timeout: float
    ) -> subprocess.CompletedProcess[bytes]: ...


def _require(ok: bool, err: type[Exception], msg: str) -> None:
    if not ok:
        raise err(msg)


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _md5_base64(payload: bytes) -> str:
    return base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode("ascii")


def _default_gcloud_runner(
    args: tp.Sequence[str], *, check: bool, capture_output: bool, timeout: float
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, check=check, capture_output=capture_output, timeout=timeout, env=provider_cli_env())


@contextlib.contextmanager
def _temp_payload_file(payload: bytes, *, directory: Path | None = None) -> tp.Iterator[tuple[Path, os.stat_result]]:
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as h:
            h.write(payload)
            h.flush()
            os.fsync(h.fileno())
            st = os.fstat(h.fileno())
            temp_path = Path(h.name)
        yield temp_path, st
    finally:
        if temp_path is not None:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)


_GCS_HTTP_CLIENT_LOCK = threading.Lock()
_GCS_HTTP_CLIENT: httpx.Client | None = None


def _pooled_gcs_http_client() -> httpx.Client:
    global _GCS_HTTP_CLIENT
    if (client := _GCS_HTTP_CLIENT) is None or client.is_closed:
        with _GCS_HTTP_CLIENT_LOCK:
            if _GCS_HTTP_CLIENT is None or _GCS_HTTP_CLIENT.is_closed:
                limits = httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0)
                _GCS_HTTP_CLIENT = httpx.Client(follow_redirects=False, limits=limits)
            client = _GCS_HTTP_CLIENT
    return client


def _close_pooled_gcs_http_client() -> None:
    global _GCS_HTTP_CLIENT
    with _GCS_HTTP_CLIENT_LOCK:
        client, _GCS_HTTP_CLIENT = _GCS_HTTP_CLIENT, None
    if client is not None and not client.is_closed:
        client.close()


atexit.register(_close_pooled_gcs_http_client)


def _gcs_http(
    method: str, url: str, headers: tp.Mapping[str, str], timeout_s: float, **opts: tp.Any
) -> tuple[int, dict[str, str], bytes]:
    kw: dict[str, tp.Any] = {"headers": dict(headers), "timeout": httpx.Timeout(timeout_s)}
    if (content := opts.get("content")) is not None:
        kw["content"] = content
    max_bytes: int | None = opts.get("max_bytes")
    trust_env: bool = opts.get("trust_env", True)
    cm: tp.Any = (
        contextlib.nullcontext(_pooled_gcs_http_client())
        if trust_env
        else httpx.Client(follow_redirects=False, trust_env=False)
    )
    try:
        with cm as client, client.stream(method, url, **kw) as resp:
            if method == "GET" and max_bytes is not None and (cl := resp.headers.get("content-length")) is not None:
                if len(cl) > 20 or not cl.isascii() or not cl.isdigit() or int(cl) > max_bytes:
                    raise _GCSInventoryResponseTooLarge
            body = bytearray()
            for chunk in resp.iter_raw() if max_bytes is None else resp.iter_bytes():
                if max_bytes is not None and len(body) + len(chunk) > max_bytes:
                    raise _GCSInventoryResponseTooLarge
                body.extend(chunk)
            return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, bytes(body)
    except _GCSInventoryResponseTooLarge:
        raise
    except httpx.TimeoutException as exc:
        raise TimeoutError from exc
    except httpx.HTTPError as exc:
        raise OSError from exc


def _httpx_gcs_inventory_transport(
    url: str, *, headers: tp.Mapping[str, str], timeout_seconds: float, maximum_response_bytes: int
) -> tuple[int, bytes]:
    s, _, b = _gcs_http("GET", url, headers, timeout_seconds, max_bytes=maximum_response_bytes)
    return s, b


def _httpx_gcs_upload_transport(
    url: str, *, headers: tp.Mapping[str, str], content: bytes, timeout_seconds: float, maximum_response_bytes: int
) -> tuple[int, bytes]:
    s, _, b = _gcs_http("POST", url, headers, timeout_seconds, content=content, max_bytes=maximum_response_bytes)
    return s, b


def _httpx_gcs_download_transport(
    url: str, *, headers: tp.Mapping[str, str], timeout_seconds: float
) -> tuple[int, tp.Mapping[str, str], bytes]:
    return _gcs_http("GET", url, headers, timeout_seconds)


class _GcsTokenCache:
    """Thread-safe short-lived cache for ambient GCS bearer tokens."""

    def __init__(self, source: tp.Callable[[], str | None], *, ttl_s: float = _GCS_ACCESS_TOKEN_REUSE_SECONDS) -> None:
        self._source = source
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at = 0.0

    def get(self, *, refresh: bool = False) -> str | None:
        with self._lock:
            if not refresh and self._token is not None and time.monotonic() < self._expires_at:
                return self._token
            self._token = self._source() or None
            self._expires_at = (time.monotonic() + self._ttl_s) if self._token else 0.0
            return self._token

    def forget(self, token: str) -> None:
        with self._lock:
            if self._token == token:
                self._token = None
                self._expires_at = 0.0


def _gcloud_inventory_access_token() -> str:
    """Read an ephemeral OAuth token from ambient gcloud credentials."""
    cmd = ["gcloud", "auth", "print-access-token"]
    try:
        done = subprocess.run(cmd, check=False, capture_output=True, timeout=10.0, env=provider_cli_env())
    except (OSError, subprocess.SubprocessError):
        raise ManagedArtifactInventoryError("ambient GCS credential lookup failed") from None
    _require(done.returncode == 0, ManagedArtifactInventoryError, "ambient GCS credential lookup failed")
    raw = done.stdout
    bad = "ambient GCS credential lookup returned an invalid access token"
    _require(isinstance(raw, bytes) and len(raw) <= _MAX_GCS_TOKEN_BYTES, ManagedArtifactInventoryError, bad)
    try:
        return raw.decode("ascii").strip()
    except UnicodeDecodeError:
        raise ManagedArtifactInventoryError(bad) from None


def _ambient_gcs_inventory_access_token() -> str:
    with contextlib.suppress(ManagedArtifactInventoryError):
        return _gcloud_inventory_access_token()
    err = "ambient GCS credential lookup failed"
    hdrs = {"Accept-Encoding": "identity", "Metadata-Flavor": "Google"}
    try:
        lim = _MAX_GCS_TOKEN_BYTES * 2
        st, rh, raw = _gcs_http("GET", _GCS_METADATA_TOKEN_URL, hdrs, 2.0, max_bytes=lim, trust_env=False)
        doc = json.loads(raw) if st == 200 and rh.get("metadata-flavor") == "Google" else None
    except (_GCSInventoryResponseTooLarge, OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ManagedArtifactInventoryError(err) from None
    allowed = {"access_token", "expires_in", "token_type"}
    if not isinstance(doc, dict) or set(doc) - allowed or not isinstance(doc.get("access_token"), str):
        raise ManagedArtifactInventoryError(err)
    return doc["access_token"]


def _encode_bounded(
    value: object, encoding: str, max_bytes: int, err: type[Exception], bad: str, big: str | None = None
) -> bytes:
    _require(isinstance(value, str), err, bad)
    assert isinstance(value, str)
    try:
        raw = value.encode(encoding)
    except UnicodeEncodeError:
        raise err(bad) from None
    _require(len(raw) <= max_bytes, err, big or bad)
    return raw


def _validate_inventory_page_request(cursor: str | None, limit: int) -> str | None:
    msg = f"managed artifact inventory limit must be between 1 and {MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE}"
    _require(require_int(limit, msg) <= MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE, ValueError, msg)
    if cursor is not None:
        if not isinstance(cursor, str) or not cursor.strip():
            raise ValueError("managed artifact inventory cursor must not be blank")
        bad = "managed artifact inventory cursor must be valid UTF-8"
        _encode_bounded(cursor, "utf-8", 512, ValueError, bad, "managed artifact inventory cursor is too large")
        parse_managed_uri(cursor)
    return cursor


def _validate_object_id(kind: ManagedArtifactKind, object_id: str) -> str:
    ca = kind in CONTENT_ADDRESSED_KINDS
    desc = "a lowercase SHA-256 digest" if ca else "a safe result identifier"
    if not isinstance(object_id, str) or not (_CALLABLE_ID if ca else _RESULT_ID).fullmatch(object_id):
        raise InvalidManagedArtifactURI(f"{kind.value} object ID must be {desc}")
    return object_id


def _uri(kind: ManagedArtifactKind, object_id: str) -> str:
    return ManagedArtifactRef(kind, _validate_object_id(kind, object_id)).uri


def callable_uri(sha256: str) -> str:
    """Build a canonical managed URI for a content-addressed callable."""
    return _uri(ManagedArtifactKind.CALLABLES, sha256)


def workspace_uri(sha256: str) -> str:
    """Build a canonical managed URI for a content-addressed workspace bundle."""
    return _uri(ManagedArtifactKind.WORKSPACES, sha256)


def result_uri(result_id: str) -> str:
    """Build a canonical managed URI for a result object."""
    return _uri(ManagedArtifactKind.RESULTS, result_id)


def log_uri(workload_id: str, attempt: int, rank: int) -> str:
    """Build a canonical managed URI for one rank's archived logs."""
    _require(
        attempt >= 1 and rank >= 0,
        InvalidManagedArtifactURI,
        "log archives require a positive attempt and a non-negative rank",
    )
    return _uri(ManagedArtifactKind.LOGS, f"{workload_id}-a{attempt}-r{rank}")


def log_manifest_uri(workload_id: str, attempt: int) -> str:
    """Build a canonical managed URI for one attempt's archive manifest."""
    _require(attempt >= 1, InvalidManagedArtifactURI, "log archive manifests require a positive attempt")
    return _uri(ManagedArtifactKind.LOGS, f"{workload_id}-a{attempt}-manifest")


def log_chunk_object_prefix(workload_id: str, attempt: int) -> str:
    """Return the object-ID prefix shared by every incremental log chunk of one attempt."""
    _require(attempt >= 1, InvalidManagedArtifactURI, "log chunks require a positive attempt")
    return f"{workload_id}-a{attempt}-c"


def log_chunk_uri_prefix(workload_id: str, attempt: int) -> str:
    """Return the URI prefix shared by every incremental log chunk of one attempt."""
    return f"eyvan://{ManagedArtifactKind.LOGS.value}/{log_chunk_object_prefix(workload_id, attempt)}"


def log_chunk_uri(workload_id: str, attempt: int, sequence: int) -> str:
    """Build a canonical managed URI for one zero-padded incremental log chunk."""
    if attempt < 1 or sequence < 0:
        raise InvalidManagedArtifactURI("log chunks require a positive attempt and a non-negative sequence")
    _require(
        sequence <= LOG_CHUNK_MAX_SEQUENCE,
        InvalidManagedArtifactURI,
        f"log chunk sequence must not exceed {LOG_CHUNK_MAX_SEQUENCE}",
    )
    obj_id = f"{log_chunk_object_prefix(workload_id, attempt)}{sequence:0{LOG_CHUNK_SEQUENCE_DIGITS}d}"
    return _uri(ManagedArtifactKind.LOGS, obj_id)


def log_chunk_sequence(uri: str, workload_id: str, attempt: int) -> int | None:
    """Return the sequence number a chunk URI names, or ``None`` if it names no chunk."""
    prefix = log_chunk_uri_prefix(workload_id, attempt)
    return int(s) if uri.startswith(prefix) and _LOG_CHUNK_SEQUENCE.fullmatch(s := uri[len(prefix) :]) else None


def parse_managed_uri(uri: str) -> ManagedArtifactRef:
    """Parse a canonical ``eyvan://`` artifact URI without path normalization."""
    if not isinstance(uri, str):
        raise InvalidManagedArtifactURI("managed artifact URI must be a string")
    parsed = urlsplit(uri)
    if parsed.scheme != "eyvan" or parsed.query or parsed.fragment:
        raise InvalidManagedArtifactURI("managed artifact URI must use eyvan:// without query or fragment")
    try:
        kind = ManagedArtifactKind(parsed.netloc)
    except ValueError as exc:
        kinds = ", ".join(sorted(m.value for m in ManagedArtifactKind))
        raise InvalidManagedArtifactURI(f"managed artifact URI kind must be one of: {kinds}") from exc
    if not parsed.path.startswith("/") or parsed.path.count("/") != 1:
        raise InvalidManagedArtifactURI("managed artifact URI must contain exactly one object ID")
    ref = ManagedArtifactRef(kind, _validate_object_id(kind, parsed.path[1:]))
    _require(uri == ref.uri, InvalidManagedArtifactURI, "managed artifact URI must use its canonical form")
    return ref


def is_managed_uri(uri: str) -> bool:
    """Return whether ``uri`` is a canonical managed artifact URI."""
    try:
        parse_managed_uri(uri)
    except InvalidManagedArtifactURI:
        return False
    return True


def _validate_scope_value(value: str, name: str, *, max_length: int = 128) -> str:
    ok = isinstance(value, str) and bool(value.strip()) and len(value) <= max_length
    _require(ok, ValueError, f"{name} must be a non-empty string of at most {max_length} characters")
    return value


def storage_scope(org_id: str, project_id: str) -> str:
    """Return the opaque physical namespace for one organization project."""
    pair = (_validate_scope_value(org_id, "org_id"), _validate_scope_value(project_id, "project_id"))
    return f"scope_{_sha256_hex(json.dumps(pair, ensure_ascii=True, separators=(',', ':')).encode())}"


def _validate_payload(ref: ManagedArtifactRef, payload: bytes) -> tuple[bytes, str]:
    _require(isinstance(payload, bytes), TypeError, "managed artifact payload must be bytes")
    digest = _sha256_hex(payload)
    if ref.kind in CONTENT_ADDRESSED_KINDS and not hmac.compare_digest(digest, ref.object_id):
        raise ValueError(f"{ref.kind.value} payload does not match its content-addressed URI")
    return payload, digest


def _finalize_read(ref: ManagedArtifactRef, payload: bytes, meta: ManagedArtifactObjectMetadata) -> ManagedArtifactRead:
    if ref.kind in CONTENT_ADDRESSED_KINDS and (not meta.sha256 or not hmac.compare_digest(meta.sha256, ref.object_id)):
        raise ManagedArtifactConflictError(
            "managed artifact bytes do not match their content-addressed URI", current_metadata=meta
        )
    return ManagedArtifactRead._from_verified(payload, meta)


def _relative_object_path(ref: ManagedArtifactRef, org_id: str, project_id: str) -> Path:
    name = f"{ref.object_id}{_OBJECT_EXTENSIONS[ref.kind]}"
    return Path("scopes", storage_scope(org_id, project_id), ref.kind.value, name)


def _parse_stored_filename(kind: ManagedArtifactKind, filename: str, *, gcs: bool) -> ManagedArtifactRef:
    ext = _OBJECT_EXTENSIONS[kind]
    if gcs:
        ext_e = "GCS inventory returned an object with an unexpected extension"
        id_e = "GCS inventory returned a non-canonical managed artifact ID"
    else:
        ext_e = f"managed artifact inventory found an unexpected file in {kind.value!r}"
        id_e = f"managed artifact inventory found a non-canonical object in {kind.value!r}"
    _require(filename.endswith(ext), ManagedArtifactInventoryError, ext_e)
    try:
        ref = ManagedArtifactRef(kind, _validate_object_id(kind, filename[: -len(ext)]))
    except (InvalidManagedArtifactURI, ValueError):
        raise ManagedArtifactInventoryError(id_e) from None
    _require(filename == f"{ref.object_id}{ext}", ManagedArtifactInventoryError, id_e)
    return ref


def _digest_matches(size: int, sha: str | None, payload: bytes, digest: str) -> bool:
    return size == len(payload) and sha is not None and hmac.compare_digest(sha, digest)


def _parse_uint64(value: object, desc: str, minimum: int, err_cls: type[Exception] = ValueError) -> int:
    if (
        not isinstance(value, str)
        or not (0 < len(value) <= 20)
        or not (value.isascii() and value.isdigit())
        or (len(value) > 1 and value[0] == "0")
    ):
        raise err_cls(f"{desc} must contain canonical unsigned integers" if err_cls is ValueError else desc)
    if not minimum <= (parsed := int(value)) <= (1 << 64) - 1:
        raise err_cls(f"{desc} is outside the supported numeric range" if err_cls is ValueError else desc)
    return parsed


def _validate_ascii_token(value: object, max_bytes: int, err: str) -> str:
    raw = _encode_bounded(value, "ascii", max_bytes, ManagedArtifactInventoryError, err)
    assert isinstance(value, str)
    _require(
        bool(value) and value == value.strip() and all(0x21 <= b <= 0x7E for b in raw),
        ManagedArtifactInventoryError,
        err,
    )
    return value


def _ino(st: os.stat_result) -> tuple[int, int]:
    return (st.st_dev, st.st_ino)


def _lstat(dir_fd: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _hardlink(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
    os.link(src, dst, src_dir_fd=src_fd, dst_dir_fd=dst_fd, follow_symlinks=False)


def _fsync(*fds: int) -> None:
    for fd in fds:
        os.fsync(fd)


def _slice_page(items: list[ManagedArtifactObjectMetadata], limit: int) -> ManagedArtifactInventoryPage:
    selected = tuple(items[:limit])
    return ManagedArtifactInventoryPage(selected, selected[-1].uri if len(items) > limit else None)


@contextlib.contextmanager
def _delete_oserror(msg: str) -> tp.Iterator[None]:
    try:
        yield
    except OSError as exc:
        raise ManagedArtifactDeleteInconclusiveError(msg) from exc


class _LocalObjectVersion(tp.NamedTuple):
    device: int
    inode: int
    ctime_ns: int
    generation_digest: str | None = None


class _LocalTxCtx(tp.NamedTuple):
    gen_fd: int
    dir_fd: int
    relative: Path
    ref: ManagedArtifactRef


_LOCAL_DELETE_RE = re.compile(
    r"^\.delete-v1-(?P<layout>[12])-(?P<digest>[0-9a-f]{64})-(?P<device>0|[1-9][0-9]*)-(?P<inode>0|[1-9][0-9]*)-(?P<ctime_ns>0|[1-9][0-9]*)$"
)
_DELETE_PAYLOAD_ENTRIES = frozenset({"destroyed-anchor", "detached", "preserved-anchor", "replacement-anchor"})
_DELETE_RECEIPT_ENTRIES = _DELETE_PAYLOAD_ENTRIES | {"cleanup-safe", "complete", "validated"}


class _LocalDeleteIntent(tp.NamedTuple):
    layout: int
    digest: str
    device: int
    inode: int
    ctime_ns: int

    @property
    def directory_name(self) -> str:
        return f".delete-v1-{self.layout}-{self.digest}-{self.device}-{self.inode}-{self.ctime_ns}"

    @property
    def trash_directory_name(self) -> str:
        return self.directory_name.replace(".delete-", ".trash-", 1)

    def matches_version(self, v: _LocalObjectVersion) -> bool:
        same = (self.device, self.inode, self.ctime_ns) == (v.device, v.inode, v.ctime_ns)
        same_anchor = (self.layout == 2) == (v.generation_digest is not None)
        return same and same_anchor and v.generation_digest in (None, self.digest)

    @classmethod
    def parse(cls, name: str, *, trash: bool = False) -> _LocalDeleteIntent:
        _require(not trash or name.startswith(".trash-"), ValueError, "local deletion trash receipt name is invalid")
        cand = name.replace(".trash-", ".delete-", 1) if trash else name
        if (m := _LOCAL_DELETE_RE.fullmatch(cand)) is None:
            raise ValueError("local deletion transaction name is invalid")
        dev, ino, ctime = (
            _parse_uint64(m.group(k), "local deletion transaction", 0) for k in ("device", "inode", "ctime_ns")
        )
        intent = cls(int(m.group("layout")), m.group("digest"), dev, ino, ctime)
        if trash and intent.trash_directory_name != name:
            raise ValueError("local deletion trash receipt name is invalid")
        return intent


_Intent = _LocalDeleteIntent


def _parse_local_object_version(version: str) -> _LocalObjectVersion:
    if not isinstance(version, str) or not version.startswith("local:"):
        raise ValueError("local managed artifact version must use the local: prefix")
    parts = version.split(":")
    if len(parts) == 4:
        numeric = parts[1:]
        gen_digest = None
    elif len(parts) == 6 and parts[1] == "2" and _CALLABLE_ID.fullmatch(parts[2]):
        numeric = parts[3:]
        gen_digest = parts[2]
    else:
        raise ValueError("local managed artifact version must contain a supported immutable file identity")
    dev, ino, ctime = (_parse_uint64(p, "local managed artifact version", 0) for p in numeric)
    return _LocalObjectVersion(dev, ino, ctime, gen_digest)


def _parse_gcs_object_version(version: str) -> int:
    if not isinstance(version, str) or not version.startswith("gcs:") or len(parts := version.split(":")) != 2:
        raise ValueError("GCS managed artifact version must use gcs:<generation>")
    return _parse_uint64(parts[1], "GCS managed artifact generation", 1)


class _VersionedStoreCompatMixin:
    """Shared ``put``/``get``/``exists``/``delete`` compatibility wrappers."""

    def put(self, uri: str, payload: bytes, *, org_id: str, project_id: str) -> str:
        return self.put_versioned(uri, payload, org_id=org_id, project_id=project_id).metadata.uri  # type: ignore[attr-defined]

    def get(self, uri: str, *, org_id: str, project_id: str) -> bytes:
        return self.get_versioned(uri, org_id=org_id, project_id=project_id).payload  # type: ignore[attr-defined]

    def exists(self, uri: str, *, org_id: str, project_id: str) -> bool:
        parse_managed_uri(uri)
        return self.stat(uri, org_id=org_id, project_id=project_id) is not None  # type: ignore[attr-defined]

    def delete(self, uri: str, *, org_id: str, project_id: str) -> bool:
        if (cur := self.stat(uri, org_id=org_id, project_id=project_id)) is None:  # type: ignore[attr-defined]
            return False
        res = self.delete_versioned(uri, org_id=org_id, project_id=project_id, object_version=cur.object_version)  # type: ignore[attr-defined]
        return res.status is ManagedArtifactDeleteStatus.DELETED


class LocalManagedArtifactStore(_VersionedStoreCompatMixin):
    """Immutable local storage with hard-link generation anchors and crash-safe delete transactions."""

    _LOCK_DIRECTORY = ".locks"
    _LOCK_LAYOUT_DIRECTORY = "layout-v2"
    _LOCK_STRIPES = 16
    _GENERATION_DIRECTORY = ".generations"

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).expanduser().resolve()
        create_private_directory(self.root)
        self._ensure_lock_layout()

    def _ensure_lock_layout(self) -> None:
        err = "local artifact lock layout requires quiesced operator maintenance; legacy files preserved"
        need_init = False
        try:
            with self._open_directory((self._LOCK_DIRECTORY, self._LOCK_LAYOUT_DIRECTORY), create=False, control=True):
                pass
        except FileNotFoundError:
            need_init = True
            with self._open_directory((), create=False) as rfd, os.scandir(rfd) as ents:
                _require(next(ents, None) is None, InvalidManagedArtifactURI, err)
                os.mkdir(self._LOCK_DIRECTORY, 0o700, dir_fd=rfd)
                os.fsync(rfd)
        allowed = {self._LOCK_LAYOUT_DIRECTORY, *(f"stripe-{i:02x}.lock" for i in range(self._LOCK_STRIPES))}
        with self._open_directory((self._LOCK_DIRECTORY,), create=False, control=True) as lfd:
            if need_init:
                os.mkdir(self._LOCK_LAYOUT_DIRECTORY, 0o700, dir_fd=lfd)
                os.fsync(lfd)
            with os.scandir(lfd) as ents:
                _require(all(entry.name in allowed for entry in ents), InvalidManagedArtifactURI, err)

    @staticmethod
    def _translate_unsafe_path(exc: OSError) -> tp.NoReturn:
        if exc.errno in _UNSAFE_ERRNOS:
            msg = "managed artifact storage path cannot contain symbolic links, special files, or non-directories"
            raise InvalidManagedArtifactURI(msg) from exc
        raise exc

    @staticmethod
    def _validate_control_dir(fd: int) -> None:
        m = os.fstat(fd)
        uid = getattr(os, "geteuid", lambda: m.st_uid)()
        ok = S_ISDIR(m.st_mode) and m.st_uid == uid and not (m.st_mode & (S_IWGRP | S_IWOTH))
        _require(
            ok, InvalidManagedArtifactURI, "managed artifact control directories must be owner-only real directories"
        )

    @classmethod
    def _safe_open(cls, name: str | Path, flags: int, mode: int = 0o600, *, dir_fd: int | None = None) -> int:
        try:
            return os.open(name, flags, mode) if dir_fd is None else os.open(name, flags, mode, dir_fd=dir_fd)
        except OSError as exc:
            cls._translate_unsafe_path(exc)

    @classmethod
    def _open_dir_entry(cls, parent_fd: int | None, name: str | Path, *, create: bool = False) -> int:
        if create and parent_fd is not None:
            try:
                os.mkdir(name, 0o700, dir_fd=parent_fd)
                os.fsync(parent_fd)
            except FileExistsError:
                pass
            except OSError as exc:
                cls._translate_unsafe_path(exc)
        return cls._safe_open(name, _DIR_FLAGS, dir_fd=parent_fd)

    @contextlib.contextmanager
    def _open_directory(self, components: tp.Sequence[str], *, create: bool, control: bool = False) -> tp.Iterator[int]:
        fds: list[int] = []
        try:
            fds.append(self._open_dir_entry(None, self.root))
            self._validate_control_dir(fds[-1])
            for part in components:
                if not part or part in {".", ".."} or "/" in part:
                    raise InvalidManagedArtifactURI("managed artifact storage path contains an unsafe component")
                fds.append(self._open_dir_entry(fds[-1], part, create=create))
            if control:
                self._validate_control_dir(fds[-1])
            yield fds[-1]
        finally:
            for fd in reversed(fds):
                os.close(fd)

    @contextlib.contextmanager
    def _open_subdir(self, parent_fd: int, name: str, *, create: bool = False, trash: bool = False) -> tp.Iterator[int]:
        try:
            fd = self._open_dir_entry(parent_fd, name, create=create)
        except (OSError, InvalidManagedArtifactURI) as exc:
            if trash and not isinstance(exc, FileNotFoundError):
                raise ManagedArtifactDeleteInconclusiveError("local deletion trash receipt could not be opened") from exc
            raise
        try:
            self._validate_control_dir(fd)
            yield fd
        except InvalidManagedArtifactURI as exc:
            if trash:
                raise ManagedArtifactDeleteInconclusiveError("local deletion trash receipt is unsafe") from exc
            raise
        finally:
            os.close(fd)

    @staticmethod
    def _object_key(relative: Path) -> str:
        return _sha256_hex(relative.as_posix().encode("ascii"))

    def _relative_object(self, reference: ManagedArtifactRef, org_id: str, project_id: str) -> Path:
        return _relative_object_path(reference, org_id, project_id)

    @contextlib.contextmanager
    def _open_generation_directory(self, relative: Path, *, create: bool) -> tp.Iterator[int]:
        key = self._object_key(relative)
        with self._open_directory((self._GENERATION_DIRECTORY,), create=create, control=True) as parent_fd:
            with self._open_subdir(parent_fd, key, create=create) as fd:
                identity = _ino(os.fstat(fd))
                yield fd
            if create:
                if (cur := _lstat(parent_fd, key)) is None or _ino(cur) != identity:
                    raise ManagedArtifactDeleteInconclusiveError("local generation directory identity changed")
                try:
                    os.rmdir(key, dir_fd=parent_fd)
                    os.fsync(parent_fd)
                except OSError as exc:
                    if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                        raise

    @contextlib.contextmanager
    def _object_lock(self, reference: ManagedArtifactRef, org_id: str, project_id: str) -> tp.Iterator[None]:
        stripe = int(self._object_key(self._relative_object(reference, org_id, project_id)), 16) % self._LOCK_STRIPES
        lock_name = f"stripe-{stripe:02x}.lock"
        flags = os.O_RDWR | _FILE_FLAGS
        with self._open_directory((self._LOCK_DIRECTORY,), create=True, control=True) as lock_fd:
            while True:
                try:
                    fd = self._safe_open(lock_name, flags, dir_fd=lock_fd)
                    break
                except FileNotFoundError:
                    with contextlib.suppress(FileExistsError):
                        fd = self._safe_open(lock_name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=lock_fd)
                        break
            try:
                meta = os.fstat(fd)
                if not S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                    raise InvalidManagedArtifactURI("managed artifact lock must be an unlinked regular file")
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @contextlib.contextmanager
    def _open_rel(self, rel: Path) -> tp.Iterator[int]:
        with self._open_directory(rel.parts[:-1], create=False) as d, self._opened_object(d, rel.name) as fd:
            yield fd

    @contextlib.contextmanager
    def _locked_tx(self, ref: ManagedArtifactRef, org_id: str, project_id: str) -> tp.Iterator[_LocalTxCtx]:
        rel = self._relative_object(ref, org_id, project_id)
        with (
            self._object_lock(ref, org_id, project_id),
            self._open_directory(rel.parts[:-1], create=True) as dir_fd,
            self._open_generation_directory(rel, create=True) as gen_fd,
        ):
            yield _LocalTxCtx(gen_fd, dir_fd, rel, ref)

    @staticmethod
    def _regular_stat(fd: int, *, conflict: bool = False) -> os.stat_result:
        meta = os.fstat(fd)
        if not S_ISREG(meta.st_mode):
            if conflict:
                raise ManagedArtifactConflictError("managed artifact target is not a regular file")
            raise InvalidManagedArtifactURI("managed artifact object must be a regular file")
        _require(
            meta.st_nlink >= 1,
            ManagedArtifactVersionMismatchError,
            "managed artifact object was unlinked while observed",
        )
        return meta

    @staticmethod
    def _stable_stat(m: os.stat_result) -> tuple[int, ...]:
        return (m.st_mode, m.st_dev, m.st_ino, m.st_nlink, m.st_size, m.st_mtime_ns, m.st_ctime_ns)

    @classmethod
    @contextlib.contextmanager
    def _opened_object(cls, dir_fd: int, name: str) -> tp.Iterator[int]:
        fd = cls._safe_open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=dir_fd)
        try:
            yield fd
        finally:
            os.close(fd)

    def _stat_entry(
        self, dfd: int, name: str, ident: tuple[int, int] | None = None, conflict: bool = False, quiet: bool = False
    ) -> os.stat_result | None:
        try:
            with self._opened_object(dfd, name) as fd:
                meta = self._regular_stat(fd, conflict=conflict)
                return meta if (ident is None or _ino(meta) == ident) else None
        except FileNotFoundError:
            return None
        except InvalidManagedArtifactURI:
            if quiet:
                return None
            raise

    @classmethod
    def _read_fd(cls, fd: int, retain: bool, conflict: bool = False) -> tuple[bytes | None, str, os.stat_result]:
        before = cls._regular_stat(fd, conflict=conflict)
        os.lseek(fd, 0, os.SEEK_SET)
        sz = before.st_size if retain and 0 < before.st_size <= 64 * _STREAM_CHUNK_BYTES else _STREAM_CHUNK_BYTES
        first = os.read(fd, sz)
        trailing = os.read(fd, _STREAM_CHUNK_BYTES) if retain and first and len(first) == before.st_size else b""
        payload: bytes | None
        if retain and len(first) == before.st_size and not trailing:
            payload = first
            digest_hex = _sha256_hex(first)
        else:
            hasher = hashlib.sha256(first)
            chunks = ([first] if first else []) if retain else None
            part = trailing
            while part or (first and (part := os.read(fd, _STREAM_CHUNK_BYTES))):
                hasher.update(part)
                if chunks is not None:
                    chunks.append(part)
                part = b""
            payload = b"".join(chunks) if chunks is not None else None
            digest_hex = hasher.hexdigest()
        after = cls._regular_stat(fd, conflict=conflict)
        if cls._stable_stat(after) != cls._stable_stat(before):
            raise ManagedArtifactVersionMismatchError("managed artifact object changed while it was read")
        return payload, digest_hex, after

    @staticmethod
    def _write_descriptor(descriptor: int, payload: bytes) -> None:
        remaining = memoryview(payload)
        while remaining:
            if (written := os.write(descriptor, remaining)) <= 0:
                raise OSError("managed artifact generation write made no progress")
            remaining = remaining[written:]
        os.fsync(descriptor)

    def _meta_from_obs(
        self,
        uri: str,
        rel: Path,
        digest: str,
        meta: os.stat_result,
        *,
        conflict: bool = False,
        gen_fd: int | None = None,
    ) -> ManagedArtifactObjectMetadata:
        anchor: os.stat_result | None = None
        try:
            if gen_fd is not None:
                anchor = self._stat_entry(gen_fd, f"{digest}.artifact", conflict=conflict)
            else:
                with self._open_generation_directory(rel, create=False) as gfd:
                    anchor = self._stat_entry(gfd, f"{digest}.artifact", conflict=conflict)
        except FileNotFoundError:
            pass
        except InvalidManagedArtifactURI:
            if conflict:
                raise ManagedArtifactConflictError("managed artifact generation anchor is unsafe") from None
            raise
        err_cls = ManagedArtifactConflictError if conflict else InvalidManagedArtifactURI
        anchored = anchor is not None and _ino(anchor) == _ino(meta)
        _require(not anchored or meta.st_nlink == 2, err_cls, "managed artifact generation has unexpected hard links")
        _require(anchored or meta.st_nlink == 1, err_cls, "managed artifact object has an unrecognized hard link")
        prefix = f"local:2:{digest}" if anchored else "local"
        return ManagedArtifactObjectMetadata(
            uri, meta.st_size, f"{prefix}:{meta.st_dev}:{meta.st_ino}:{meta.st_ctime_ns}", sha256=digest
        )

    def _observe(
        self, fd: int, uri: str, rel: Path, *, conflict: bool = False, gen_fd: int | None = None
    ) -> ManagedArtifactObjectMetadata:
        _, digest, meta = self._read_fd(fd, False, conflict)
        return self._meta_from_obs(uri, rel, digest, meta, conflict=conflict, gen_fd=gen_fd)

    def _current_meta(
        self, dir_fd: int, rel: Path, uri: str, *, gen_fd: int | None = None
    ) -> ManagedArtifactObjectMetadata | None:
        try:
            with self._opened_object(dir_fd, rel.name) as fd:
                return self._observe(fd, uri, rel, conflict=True, gen_fd=gen_fd)
        except FileNotFoundError:
            return None

    def _existing_write(self, ctx: _LocalTxCtx, payload: bytes, digest: str) -> ManagedArtifactWrite | None:
        if (existing := self._current_meta(ctx.dir_fd, ctx.relative, ctx.ref.uri, gen_fd=ctx.gen_fd)) is None:
            return None
        if not _digest_matches(existing.size_bytes, existing.sha256, payload, digest):
            raise ManagedArtifactConflictError(
                "managed object already contains different bytes", current_metadata=existing
            )
        return ManagedArtifactWrite(existing, created=False)

    def _recover_generation_stage(self, gen_fd: int, filename: str, payload: bytes, digest: str) -> None:
        staging = f".pending-{filename}.tmp"
        with contextlib.suppress(FileNotFoundError), self._opened_object(gen_fd, staging) as fd:
            meta = self._regular_stat(fd, conflict=True)
            if meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
                raise ManagedArtifactWriteInconclusiveError("managed artifact staging ownership is unsafe")
            if meta.st_nlink == 2:
                with self._opened_object(gen_fd, filename) as anchor:
                    _, a_dig, anc = self._read_fd(anchor, False, True)
                ok = _ino(meta) == _ino(anc) and filename == f"{a_dig}.artifact"
                if not ok or not _digest_matches(anc.st_size, a_dig, payload, digest):
                    raise ManagedArtifactWriteInconclusiveError("managed artifact staging publication is ambiguous")
            else:
                _require(
                    meta.st_nlink == 1,
                    ManagedArtifactWriteInconclusiveError,
                    "managed artifact staging has unexpected hard links",
                )
            if (cur := _lstat(gen_fd, staging)) is None or self._stable_stat(cur) != self._stable_stat(meta):
                raise ManagedArtifactWriteInconclusiveError("managed artifact staging was replaced during recovery")
            os.unlink(staging, dir_fd=gen_fd)
            os.fsync(gen_fd)

    def _open_or_create_generation(
        self, gen_fd: int, name: str, payload: bytes, digest: str
    ) -> tuple[int, bool, os.stat_result]:
        self._recover_generation_stage(gen_fd, name, payload, digest)
        try:
            fd = self._safe_open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=gen_fd)
        except FileNotFoundError:
            staging = f".pending-{name}.tmp"
            fd = self._safe_open(staging, os.O_RDWR | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o600, dir_fd=gen_fd)
            try:
                self._write_descriptor(fd, payload)
                os.fchmod(fd, 0o400)
                os.fsync(fd)
                try:
                    _hardlink(gen_fd, staging, gen_fd, name)
                    os.fsync(gen_fd)
                    w = self._regular_stat(fd, conflict=True)
                    stg = _lstat(gen_fd, staging)
                    w_ok = stg is not None and self._stable_stat(stg) == self._stable_stat(w)
                    if w_ok and w.st_nlink == 2 and w.st_size == len(payload):
                        os.unlink(staging, dir_fd=gen_fd)
                        os.fsync(gen_fd)
                        fin = self._regular_stat(fd, conflict=True)
                        f_id = (*_ino(fin), fin.st_size, fin.st_mtime_ns)
                        if fin.st_nlink == 1 and f_id == (*_ino(w), len(payload), w.st_mtime_ns):
                            return fd, True, fin
                except FileExistsError:
                    existing = self._safe_open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=gen_fd)
                    os.close(fd)
                    fd = existing
                self._recover_generation_stage(gen_fd, name, payload, digest)
            except BaseException:
                os.close(fd)
                with contextlib.suppress(
                    OSError,
                    ManagedArtifactOperationInconclusiveError,
                    ManagedArtifactConflictError,
                    InvalidManagedArtifactURI,
                ):
                    self._recover_generation_stage(gen_fd, name, payload, digest)
                raise
        try:
            _, obs_dig, meta = self._read_fd(fd, False, True)
            if not _digest_matches(meta.st_size, obs_dig, payload, digest):
                raise ManagedArtifactConflictError("managed artifact generation contains different bytes")
            if name != f"{obs_dig}.artifact":
                raise ManagedArtifactConflictError("managed artifact generation digest does not match its name")
            _require(
                meta.st_nlink in {1, 2},
                ManagedArtifactConflictError,
                "managed artifact generation has unexpected hard links",
            )
            return fd, False, meta
        except BaseException:
            os.close(fd)
            raise

    def _remove_generation_if_orphaned(self, gen_fd: int, filename: str, expected: os.stat_result) -> None:
        if (cur := self._stat_entry(gen_fd, filename)) is None:
            return
        _require(
            _ino(cur) == _ino(expected),
            ManagedArtifactWriteInconclusiveError,
            "local generation cleanup found a replacement",
        )
        if cur.st_nlink == 1:
            os.unlink(filename, dir_fd=gen_fd)
            os.fsync(gen_fd)

    def put_versioned(self, uri: str, payload: bytes, *, org_id: str, project_id: str) -> ManagedArtifactWrite:
        """Create a scoped immutable generation and return its observed digest."""
        ref = parse_managed_uri(uri)
        payload, digest = _validate_payload(ref, payload)
        with self._locked_tx(ref, org_id, project_id) as ctx:
            gen_fd, dir_fd, rel, _ = ctx
            try:
                self._recover_delete_transactions(ctx)
            except ManagedArtifactDeleteInconclusiveError as exc:
                raise ManagedArtifactWriteInconclusiveError(
                    f"local deletion recovery blocked the managed artifact write: {exc}"
                ) from exc
            if (existing := self._existing_write(ctx, payload, digest)) is not None:
                return existing
            gen_name = f"{digest}.artifact"
            gen_obj_fd, created, gen_stat = self._open_or_create_generation(gen_fd, gen_name, payload, digest)
            try:
                try:
                    _hardlink(gen_fd, gen_name, dir_fd, rel.name)
                except FileExistsError:
                    existing = self._existing_write(ctx, payload, digest)
                    self._remove_generation_if_orphaned(gen_fd, gen_name, gen_stat)
                    if existing is None:
                        raise ManagedArtifactWriteInconclusiveError(
                            "local managed artifact create was inconclusive"
                        ) from None
                    return existing
                except OSError as exc:
                    raise ManagedArtifactWriteInconclusiveError(
                        "local managed artifact create was inconclusive"
                    ) from exc
                try:
                    os.fsync(dir_fd)
                    with self._opened_object(dir_fd, rel.name) as fd:
                        cur = self._regular_stat(fd, conflict=True)
                        if _ino(cur) != _ino(gen_stat):
                            raise ManagedArtifactWriteInconclusiveError(
                                "local managed artifact was replaced during create"
                            )
                        exp_st = (gen_stat.st_mode, len(payload), gen_stat.st_mtime_ns)
                        if created and (cur.st_mode, cur.st_size, cur.st_mtime_ns) == exp_st:
                            meta = self._meta_from_obs(ref.uri, rel, digest, cur, conflict=True, gen_fd=gen_fd)
                        else:
                            meta = self._observe(fd, ref.uri, rel, conflict=True, gen_fd=gen_fd)
                except Exception as exc:
                    self._remove_generation_if_orphaned(gen_fd, gen_name, gen_stat)
                    if isinstance(exc, (ManagedArtifactConflictError, ManagedArtifactWriteInconclusiveError)):
                        raise
                    raise ManagedArtifactWriteInconclusiveError(
                        "local managed artifact create was inconclusive"
                    ) from exc
                return ManagedArtifactWrite(meta, created=True)
            finally:
                os.close(gen_obj_fd)

    def get_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str | None = None
    ) -> ManagedArtifactRead:
        """Read one current local file, optionally requiring its exact identity."""
        ref = parse_managed_uri(uri)
        if object_version is not None:
            _parse_local_object_version(object_version)
        rel = self._relative_object(ref, org_id, project_id)
        try:
            with self._open_rel(rel) as fd:
                raw_payload, digest, stat_res = self._read_fd(fd, True)
        except FileNotFoundError:
            raise FileNotFoundError("managed artifact object is absent") from None
        assert raw_payload is not None
        observed = self._meta_from_obs(ref.uri, rel, digest, stat_res)
        if object_version is not None and observed.object_version != object_version:
            raise ManagedArtifactVersionMismatchError(
                "managed artifact object version does not match", current_metadata=observed
            )
        return _finalize_read(ref, raw_payload, observed)

    def _iter_scope(
        self, scope_fd: int, org_id: str, project_id: str, cursor: str | None
    ) -> tp.Iterator[ManagedArtifactObjectMetadata]:
        known = {kind.value: kind for kind in ManagedArtifactKind}
        with os.scandir(scope_fd) as entries:
            for entry in entries:
                if entry.name not in known or entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    raise ManagedArtifactInventoryError("managed artifact inventory scope contains an unexpected entry")
                kind = known[entry.name]
                kind_fd = os.open(entry.name, _DIR_FLAGS, dir_fd=scope_fd)
                try:
                    with os.scandir(kind_fd) as children:
                        for child in children:
                            if child.is_symlink() or not child.is_file(follow_symlinks=False):
                                msg = f"managed artifact inventory kind {kind.value!r} contains a non-file entry"
                                raise ManagedArtifactInventoryError(msg)
                            ref = _parse_stored_filename(kind, child.name, gcs=False)
                            if cursor is not None and ref.uri <= cursor:
                                continue
                            try:
                                with self._opened_object(kind_fd, child.name) as fd:
                                    yield self._observe(fd, ref.uri, self._relative_object(ref, org_id, project_id))
                            except FileNotFoundError:
                                msg = "managed artifact disappeared while its inventory page was being observed"
                                raise ManagedArtifactInventoryError(msg) from None
                            except (InvalidManagedArtifactURI, ManagedArtifactVersionMismatchError) as exc:
                                raise ManagedArtifactInventoryError(
                                    "managed artifact inventory object was unsafe or unstable"
                                ) from exc
                finally:
                    os.close(kind_fd)

    def list_scope(
        self, *, org_id: str, project_id: str, cursor: str | None = None, limit: int = 1000
    ) -> ManagedArtifactInventoryPage:
        """List a bounded page from exactly one explicitly supplied local scope."""
        cursor = _validate_inventory_page_request(cursor, limit)
        try:
            with self._open_directory(("scopes", storage_scope(org_id, project_id)), create=False) as scope_fd:
                it = self._iter_scope(scope_fd, org_id, project_id, cursor)
                page = heapq.nsmallest(limit + 1, it, key=lambda m: m.uri)
        except FileNotFoundError:
            return ManagedArtifactInventoryPage(())
        except ManagedArtifactInventoryError:
            raise
        except (OSError, InvalidManagedArtifactURI) as exc:
            raise ManagedArtifactInventoryError(
                "managed artifact inventory scope must contain only real directories"
            ) from exc
        return _slice_page(page, limit)

    def stat(self, uri: str, *, org_id: str, project_id: str) -> ManagedArtifactObjectMetadata | None:
        """Observe one current local object's exact digest, size, and identity."""
        ref = parse_managed_uri(uri)
        rel = self._relative_object(ref, org_id, project_id)
        try:
            with self._open_rel(rel) as fd:
                return self._observe(fd, ref.uri, rel)
        except FileNotFoundError:
            return None
        except ManagedArtifactVersionMismatchError as exc:
            raise ManagedArtifactInventoryError("managed artifact changed during metadata observation") from exc
        except OSError as exc:
            raise ManagedArtifactInventoryError("could not observe managed artifact inventory object") from exc

    @staticmethod
    def _bounded_names(dir_fd: int, limit: int, desc: str) -> tuple[str, ...]:
        names: list[str] = []
        with _delete_oserror(f"{desc} could not be listed"), os.scandir(dir_fd) as entries:
            for entry in entries:
                _require(
                    len(names) < limit, ManagedArtifactDeleteInconclusiveError, f"{desc} exceeded its bounded scan limit"
                )
                names.append(entry.name)
        return tuple(sorted(names))

    def _cleanup_archived_delete_receipt(self, gen_fd: int, intent: _Intent) -> None:
        receipt = intent.trash_directory_name
        try:
            with self._open_subdir(gen_fd, receipt, trash=True) as r_fd:
                names = self._bounded_names(r_fd, 16, "local deletion trash receipt")
                if any(n not in _DELETE_RECEIPT_ENTRIES for n in names):
                    raise ManagedArtifactDeleteInconclusiveError(
                        "local deletion trash receipt contains an unexpected entry"
                    )
                with _delete_oserror("local deletion trash receipt cleanup failed"):
                    no_dirs = not any((m := _lstat(r_fd, n)) is not None and S_ISDIR(m.st_mode) for n in names)
                    _require(
                        no_dirs,
                        ManagedArtifactDeleteInconclusiveError,
                        "local deletion trash receipt contains a nested directory",
                    )
                    safe = self._marker_exists(r_fd, "cleanup-safe")
                    if not safe and _DELETE_PAYLOAD_ENTRIES.intersection(names):
                        return
                    for name in [n for n in names if n != "cleanup-safe"] + (["cleanup-safe"] if safe else []):
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(name, dir_fd=r_fd)
                    os.fsync(r_fd)
                    if (cur := _lstat(gen_fd, receipt)) is not None:
                        if not S_ISDIR(cur.st_mode) or _ino(os.fstat(r_fd)) != _ino(cur):
                            raise ManagedArtifactDeleteInconclusiveError(
                                "local deletion trash receipt was replaced during cleanup"
                            )
                        with contextlib.suppress(FileNotFoundError):
                            os.rmdir(receipt, dir_fd=gen_fd)
        except FileNotFoundError:
            return
        with _delete_oserror("local deletion trash receipt retirement could not be persisted"):
            os.fsync(gen_fd)

    def _archive_delete_transaction(self, gen_fd: int, intent: _Intent) -> None:
        src = intent.directory_name
        dst = intent.trash_directory_name
        with _delete_oserror("local deletion transaction could not be archived"):
            if (dst_stat := _lstat(gen_fd, dst)) is not None:
                _require(
                    S_ISDIR(dst_stat.st_mode),
                    ManagedArtifactDeleteInconclusiveError,
                    "local deletion trash receipt is unsafe",
                )
                if _lstat(gen_fd, src) is not None:
                    raise ManagedArtifactDeleteInconclusiveError(
                        "local deletion transaction collides with an existing trash receipt"
                    )
            else:
                try:
                    os.rename(src, dst, src_dir_fd=gen_fd, dst_dir_fd=gen_fd)
                    os.fsync(gen_fd)
                except FileNotFoundError:
                    return
        self._cleanup_archived_delete_receipt(gen_fd, intent)

    def _marker_exists(self, tx_fd: int, name: str) -> bool:
        if (meta := self._stat_entry(tx_fd, name)) is None:
            return False
        _require(
            meta.st_nlink == 1 and meta.st_size == 0,
            ManagedArtifactDeleteInconclusiveError,
            "local deletion transaction marker is unsafe",
        )
        return True

    def _create_marker(self, tx_fd: int, name: str) -> None:
        try:
            fd = self._safe_open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o600, dir_fd=tx_fd)
        except FileExistsError:
            _require(
                self._marker_exists(tx_fd, name),
                ManagedArtifactDeleteInconclusiveError,
                "local deletion transaction marker disappeared",
            )
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(tx_fd)

    def _open_writable_entry(self, dir_fd: int, name: str, intent: _Intent) -> tuple[int, str, os.stat_result] | None:
        identity = (intent.device, intent.inode)
        try:
            with self._opened_object(dir_fd, name) as r_fd:
                if _ino(self._regular_stat(r_fd)) != identity:
                    return None
                os.fchmod(r_fd, 0o600)
                fd = self._safe_open(name, os.O_RDWR | _FILE_FLAGS, dir_fd=dir_fd)
        except FileNotFoundError:
            return None
        try:
            _, digest, meta = self._read_fd(fd, False)
            if _ino(meta) == identity:
                return fd, digest, meta
        except Exception:
            os.close(fd)
            raise
        os.close(fd)
        return None

    def _move_anchor(
        self, gen_fd: int, tx_fd: int, anchor: str, dst: str, identity: tuple[int, int], *, replacement: bool
    ) -> None:
        quiet = not replacement
        if (dest := self._stat_entry(tx_fd, dst, quiet=quiet)) is not None:
            _require(
                _ino(dest) == identity,
                ManagedArtifactDeleteInconclusiveError,
                "local replacement anchor receipt has a different identity",
            )
            if self._stat_entry(gen_fd, anchor, identity, quiet=quiet) is not None:
                raise ManagedArtifactDeleteInconclusiveError(
                    "local deletion transaction retained duplicate generation anchors"
                )
            return
        if quiet and _lstat(tx_fd, dst) is not None:
            raise ManagedArtifactDeleteInconclusiveError("local deletion transaction anchor receipt is unsafe")
        if self._stat_entry(gen_fd, anchor, identity, quiet=quiet) is None:
            return
        with _delete_oserror("local generation anchor could not be retired durably"):
            os.rename(anchor, dst, src_dir_fd=gen_fd, dst_dir_fd=tx_fd)
        _fsync(gen_fd, tx_fd)

    def _install_preserved_replacement(
        self, generation_fd: int, directory_fd: int, relative: Path, reference: ManagedArtifactRef, payload: bytes
    ) -> ManagedArtifactObjectMetadata | None:
        digest = _sha256_hex(payload)
        if reference.kind in CONTENT_ADDRESSED_KINDS and not hmac.compare_digest(digest, reference.object_id):
            return None
        gen_name = f"{digest}.artifact"

        def _cur() -> ManagedArtifactObjectMetadata | None:
            return self._current_meta(directory_fd, relative, reference.uri, gen_fd=generation_fd)

        if (cur := _cur()) is not None:
            if not _digest_matches(cur.size_bytes, cur.sha256, payload, digest):
                return None
            with (
                _delete_oserror("preserved local replacement could not be anchored"),
                contextlib.suppress(FileExistsError),
            ):
                _hardlink(directory_fd, relative.name, generation_fd, gen_name)
            with self._opened_object(directory_fd, relative.name) as fd:
                anc = self._observe(fd, reference.uri, relative, conflict=True, gen_fd=generation_fd)
                ok = _digest_matches(anc.size_bytes, anc.sha256, payload, digest)
                if not ok or not anc.object_version.startswith(f"local:2:{digest}:"):
                    return None
                os.fsync(fd)
            _fsync(generation_fd, directory_fd)
            return anc
        gen_obj_fd, _, gen_stat = self._open_or_create_generation(generation_fd, gen_name, payload, digest)
        try:
            if gen_stat.st_nlink != 1:
                if (cur := _cur()) is not None and _digest_matches(cur.size_bytes, cur.sha256, payload, digest):
                    return cur
                raise ManagedArtifactDeleteInconclusiveError(
                    "preserved local replacement has an ambiguous generation anchor"
                )
            with _delete_oserror("local replacement could not be restored"):
                try:
                    _hardlink(generation_fd, gen_name, directory_fd, relative.name)
                except FileExistsError:
                    if (cur := _cur()) is None:
                        raise ManagedArtifactDeleteInconclusiveError(
                            "local replacement appeared without an observable current object"
                        ) from None
                    return cur
            _fsync(directory_fd, generation_fd)
            if (cur := _cur()) is None:
                raise ManagedArtifactDeleteInconclusiveError("restored local replacement disappeared")
            return cur
        finally:
            os.close(gen_obj_fd)

    def _restore_detached_replacement(self, ctx: _LocalTxCtx, tx_fd: int, intent: _Intent, *, force: bool) -> None:
        if (detached := _lstat(tx_fd, "detached")) is None:
            return
        if not S_ISREG(detached.st_mode):
            if not (S_ISLNK(detached.st_mode) or S_ISDIR(detached.st_mode)):
                with contextlib.suppress(FileExistsError, OSError):
                    _hardlink(tx_fd, "detached", ctx.dir_fd, ctx.relative.name)
                    _fsync(ctx.dir_fd, tx_fd)
            raise ManagedArtifactDeleteInconclusiveError(
                "unvalidated local replacement was retained in the deletion transaction"
            )
        try:
            with self._opened_object(tx_fd, "detached") as fd:
                payload, digest, meta = self._read_fd(fd, True)
        except FileNotFoundError:
            return
        assert payload is not None
        if not force and _ino(meta) == (intent.device, intent.inode):
            return
        self._move_anchor(ctx.gen_fd, tx_fd, f"{digest}.artifact", "replacement-anchor", _ino(meta), replacement=True)
        if self._install_preserved_replacement(ctx.gen_fd, ctx.dir_fd, ctx.relative, ctx.ref, payload) is None:
            raise ManagedArtifactDeleteInconclusiveError(
                "unvalidated local replacement was retained in the deletion transaction"
            )

    def _recover_delete_transaction(self, ctx: _LocalTxCtx, tx_fd: int, intent: _Intent) -> bool:
        if self._marker_exists(tx_fd, "complete"):
            return False
        validated = self._marker_exists(tx_fd, "validated")
        candidate: tuple[int, str, os.stat_result] | None = None
        anchored = intent.layout == 2
        anchor = f"{intent.digest}.artifact"
        identity = (intent.device, intent.inode)
        if not validated:
            has_anchor = anchored and self._stat_entry(ctx.gen_fd, anchor, identity, quiet=True) is not None
            detached = self._stat_entry(tx_fd, "detached", identity, quiet=True) is not None
            canonical = self._stat_entry(ctx.dir_fd, ctx.relative.name, identity, conflict=True) is not None
            target: tuple[int, str, int] | None = None
            if detached and (not anchored or has_anchor):
                target = (tx_fd, "detached", 2 if anchored else 1)
            elif has_anchor and not canonical:
                target = (ctx.gen_fd, anchor, 1)
            elif not detached and canonical:
                return False
            if target is not None and (candidate := self._open_writable_entry(target[0], target[1], intent)) is not None:
                fd, digest, meta = candidate
                try:
                    if digest == intent.digest and meta.st_nlink == target[2]:
                        self._create_marker(tx_fd, "validated")
                        validated = True
                finally:
                    if not validated:
                        os.close(fd)
                        candidate = None
        if validated:
            if candidate is None:
                for d_fd, name in ((ctx.gen_fd, anchor), (tx_fd, "detached"), (tx_fd, "destroyed-anchor")):
                    if (candidate := self._open_writable_entry(d_fd, name, intent)) is not None:
                        break
            if candidate is not None:
                try:
                    os.ftruncate(candidate[0], 0)
                    os.fsync(candidate[0])
                finally:
                    os.close(candidate[0])
        if anchored:
            dst = "destroyed-anchor" if validated else "preserved-anchor"
            self._move_anchor(ctx.gen_fd, tx_fd, anchor, dst, identity, replacement=False)
        self._restore_detached_replacement(ctx, tx_fd, intent, force=not validated)
        if validated:
            self._create_marker(tx_fd, "cleanup-safe")
        self._create_marker(tx_fd, "complete")
        return True

    def _run_delete_tx(self, ctx: _LocalTxCtx, intent: _Intent, *, create: bool, detach: bool = False) -> bool:
        with self._open_subdir(ctx.gen_fd, intent.directory_name, create=create) as tx_fd:
            if detach:
                if self._marker_exists(tx_fd, "complete"):
                    raise ManagedArtifactDeleteInconclusiveError("local deletion transaction identity was reused")
                if _lstat(tx_fd, "detached") is not None:
                    raise ManagedArtifactDeleteInconclusiveError(
                        "local deletion transaction already has a detached entry"
                    )
                try:
                    os.rename(ctx.relative.name, "detached", src_dir_fd=ctx.dir_fd, dst_dir_fd=tx_fd)
                except FileNotFoundError:
                    self._recover_delete_transactions(ctx)
                    recovered = False
                else:
                    _fsync(ctx.dir_fd, tx_fd)
                    recovered = self._recover_delete_transaction(ctx, tx_fd, intent)
            else:
                recovered = self._recover_delete_transaction(ctx, tx_fd, intent)
            complete = self._marker_exists(tx_fd, "complete")
        if not detach:
            _require(
                not recovered or complete,
                ManagedArtifactDeleteInconclusiveError,
                "local deletion transaction recovery was not durably completed",
            )
        if complete:
            self._archive_delete_transaction(ctx.gen_fd, intent)
        return complete

    def _recover_delete_transactions(self, ctx: _LocalTxCtx) -> tuple[_Intent, ...]:
        active: list[_Intent] = []
        archived: list[_Intent] = []
        for name in self._bounded_names(ctx.gen_fd, 256, "local generation directory"):
            if not name.startswith((".delete-", ".trash-")):
                continue
            trash = name.startswith(".trash-")
            desc = "local deletion trash receipt" if trash else "local deletion transaction"
            try:
                intent = _Intent.parse(name, trash=trash)
            except ValueError as exc:
                raise ManagedArtifactDeleteInconclusiveError(f"{desc} has an invalid identity") from exc
            with _delete_oserror(f"{desc} could not be observed"):
                meta = os.stat(name, dir_fd=ctx.gen_fd, follow_symlinks=False)
            _require(S_ISDIR(meta.st_mode), ManagedArtifactDeleteInconclusiveError, f"{desc} is not a directory")
            (archived if trash else active).append(intent)
        if set(active).intersection(archived):
            raise ManagedArtifactDeleteInconclusiveError(
                "local deletion transaction collides with an existing trash receipt"
            )
        for intent in archived:
            self._cleanup_archived_delete_receipt(ctx.gen_fd, intent)
        return (*archived, *(i for i in active if self._run_delete_tx(ctx, i, create=False)))

    def delete_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str
    ) -> ManagedArtifactDeleteResult:
        """Delete only one descriptor-verified local generation."""
        ref = parse_managed_uri(uri)
        exp = _parse_local_object_version(object_version)
        try:
            with self._locked_tx(ref, org_id, project_id) as ctx:
                gen_fd, dir_fd, rel, _ = ctx
                completed = list(self._recover_delete_transactions(ctx))
                if (cur := self._current_meta(dir_fd, rel, ref.uri, gen_fd=gen_fd)) is None:
                    if exp.generation_digest is not None:
                        ab = _Intent(2, exp.generation_digest, exp.device, exp.inode, exp.ctime_ns)
                        anc = self._stat_entry(gen_fd, f"{ab.digest}.artifact", (exp.device, exp.inode), quiet=True)
                        if anc is not None and self._run_delete_tx(ctx, ab, create=True):
                            completed.append(ab)
                    hit = any(i.matches_version(exp) for i in completed)
                    return ManagedArtifactDeleteResult(
                        ManagedArtifactDeleteStatus.DELETED if hit else ManagedArtifactDeleteStatus.ABSENT
                    )
                if cur.object_version != object_version:
                    return ManagedArtifactDeleteResult(
                        ManagedArtifactDeleteStatus.VERSION_MISMATCH, current_metadata=cur
                    )
                assert cur.sha256 is not None
                layout = 2 if exp.generation_digest is not None else 1
                intent = _Intent(layout, cur.sha256, exp.device, exp.inode, exp.ctime_ns)
                if exp.generation_digest not in (None, intent.digest):
                    raise ManagedArtifactDeleteInconclusiveError("local generation digest does not match its version")
                self._run_delete_tx(ctx, intent, create=True, detach=True)
                if (rep := self._current_meta(dir_fd, rel, ref.uri, gen_fd=gen_fd)) is not None:
                    return ManagedArtifactDeleteResult(
                        ManagedArtifactDeleteStatus.VERSION_MISMATCH, current_metadata=rep
                    )
                return ManagedArtifactDeleteResult(ManagedArtifactDeleteStatus.DELETED)
        except ManagedArtifactDeleteInconclusiveError:
            raise
        except (
            InvalidManagedArtifactURI,
            ManagedArtifactConflictError,
            ManagedArtifactVersionMismatchError,
            OSError,
        ) as exc:
            raise ManagedArtifactDeleteInconclusiveError("local managed artifact deletion was inconclusive") from exc


def _parse_gcs_root(root_uri: str) -> tuple[str, str, str]:
    ok_str = isinstance(root_uri, str) and all(0x20 <= ord(c) != 0x7F for c in root_uri)
    _require(ok_str, ValueError, "GCS managed artifact root must be a canonical URI without control characters")
    parsed = urlsplit(root_uri.rstrip("/"))
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("GCS managed artifact storage requires a gs://bucket[/prefix] URI")
    bad = any(c in parsed.netloc for c in "@:") or "%" in parsed.path
    if bad or any(c in f"{parsed.netloc}{parsed.path}" for c in "*?[]\r\n\0"):
        raise ValueError("GCS managed artifact root must use a canonical, non-wildcard bucket and prefix")
    parts = tuple(p for p in parsed.path.split("/") if p)
    if any(p in {".", ".."} for p in parts):
        raise ValueError("GCS managed artifact root cannot contain relative path components")
    prefix = "/".join(parts)
    return parsed.netloc, prefix, f"gs://{parsed.netloc}/{prefix}" if parts else f"gs://{parsed.netloc}"


def _reject_json_constant(_: str) -> tp.NoReturn:
    raise ValueError("non-standard JSON constant")


class GCSManagedArtifactStore(_VersionedStoreCompatMixin):
    """Immutable GCS storage with bounded JSON API inventory, upload, and exact-read paths."""

    def __init__(
        self,
        root_uri: str,
        *,
        runner: CommandRunner = _default_gcloud_runner,
        inventory_transport: tp.Callable[..., tuple[int, bytes]] = _httpx_gcs_inventory_transport,
        access_token_provider: tp.Callable[[], str] = _ambient_gcs_inventory_access_token,
        inventory_timeout_seconds: float = _GCS_TIMEOUT_S,
        upload_transport: tp.Callable[..., tuple[int, bytes]] | None = None,
        download_transport: tp.Callable[..., tuple[int, tp.Mapping[str, str], bytes]] | None = None,
    ):
        self._bucket, self._root_object_prefix, self.root_uri = _parse_gcs_root(root_uri)
        if not (callable(runner) and callable(inventory_transport) and callable(access_token_provider)):
            raise TypeError("GCS command runner, inventory transport, and access token provider must be callable")
        self._runner = runner
        try:
            ps = inspect.signature(runner).parameters.values()
            self._runner_accepts_timeout = any(
                p.name == "timeout" or p.kind is inspect.Parameter.VAR_KEYWORD for p in ps
            )
        except (TypeError, ValueError):
            self._runner_accepts_timeout = runner is subprocess.run
        t = inventory_timeout_seconds
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < t <= 120:
            raise ValueError("GCS inventory timeout must be between 0 and 120 seconds")
        self._inventory_transport = inventory_transport
        self._access_token_provider = access_token_provider
        self._inv_timeout_s = float(t)
        self._token_cache = _GcsTokenCache(self._fresh_access_token, ttl_s=_GCS_ACCESS_TOKEN_REUSE_SECONDS)
        default_tx = runner is _default_gcloud_runner
        upload_transport = _httpx_gcs_upload_transport if upload_transport is None and default_tx else upload_transport
        download_transport = (
            _httpx_gcs_download_transport if download_transport is None and default_tx else download_transport
        )
        for name, fn in (("upload", upload_transport), ("download", download_transport)):
            _require(fn is None or callable(fn), TypeError, f"GCS {name} transport must be callable")
        self._upload_transport = upload_transport
        self._download_transport = download_transport

    def _run_gcloud(self, args: tp.Sequence[str]) -> subprocess.CompletedProcess[bytes]:
        kw: dict[str, tp.Any] = {"check": False, "capture_output": True}
        if self._runner_accepts_timeout:
            kw["timeout"] = _GCS_TIMEOUT_S
        return self._runner(args, **kw)

    def _object_uri(self, ref: ManagedArtifactRef, org_id: str, project_id: str) -> str:
        return f"{self.root_uri}/{_relative_object_path(ref, org_id, project_id).as_posix()}"

    def _api_url(self, params: tp.Mapping[str, str], obj_name: str | None = None, root: str = _GCS_JSON_API_ROOT) -> str:
        path = f"b/{quote(self._bucket, safe='')}/o" + (f"/{quote(obj_name, safe='')}" if obj_name is not None else "")
        url = f"{root}/{path}?{urlencode(tuple(params.items()), doseq=False, safe='', quote_via=quote)}"
        msg = "GCS inventory request URL was "
        _encode_bounded(url, "ascii", 16 * 1024, ManagedArtifactInventoryError, f"{msg}invalid", f"{msg}too large")
        return url

    def _fresh_access_token(self) -> str:
        try:
            token = self._access_token_provider()
        except Exception:
            raise ManagedArtifactInventoryError("ambient GCS credential lookup failed") from None
        err = "ambient GCS credential lookup returned an invalid access token"
        return _validate_ascii_token(token, _MAX_GCS_TOKEN_BYTES, err)

    def _call_tx(
        self, fn: tp.Callable[..., tp.Any], url: str, label: str, arity: int, **kw: tp.Any
    ) -> tuple[tp.Any, ...]:
        hdrs = kw.pop("hdrs", None)
        timeout_s = kw.pop("timeout_s", _GCS_TIMEOUT_S)
        resp: tuple[tp.Any, ...] = ()
        err = f"GCS {label} transport returned an invalid response"
        for attempt in range(2):
            token = self._token_cache.get()
            assert token is not None
            req_hdrs = {"Accept-Encoding": "identity", "Authorization": f"Bearer {token}", **(hdrs or {})}
            resp = fn(url, headers=req_hdrs, timeout_seconds=timeout_s, **kw)
            if (
                not isinstance(resp, tuple)
                or len(resp) != arity
                or isinstance(resp[0], bool)
                or not isinstance(resp[0], int)
            ):
                raise ManagedArtifactInventoryError(err)
            body_ok = (
                isinstance(resp[1], bytes)
                if arity == 2
                else isinstance(resp[1], tp.Mapping) and isinstance(resp[2], bytes)
            )
            _require(body_ok, ManagedArtifactInventoryError, err)
            if resp[0] != 401 or attempt == 1:
                return resp
            self._token_cache.forget(token)
        return resp

    def _call_json_tx(
        self, fn: tp.Callable[..., tuple[int, bytes]], url: str, label: str, **kw: tp.Any
    ) -> tuple[int, bytes]:
        hdrs = {"Accept": "application/json", **(kw.pop("extra", None) or {})}
        s, b = self._call_tx(fn, url, label, 2, hdrs=hdrs, maximum_response_bytes=_MAX_GCS_BODY_BYTES, **kw)
        return s, b

    def _download_exact(
        self, ref: ManagedArtifactRef, org_id: str, project_id: str, object_version: str
    ) -> ManagedArtifactRead | None:
        if self._download_transport is None:
            return None
        try:
            gen = str(_parse_gcs_object_version(object_version))
            url = self._api_url({"alt": "media", "ifGenerationMatch": gen}, self._object_name(ref, org_id, project_id))
            status, hdrs, body = self._call_tx(self._download_transport, url, "download", 3)
        except Exception:
            return None
        low = {str(k).lower(): str(v) for k, v in hdrs.items()}
        slen = low.get("x-goog-stored-content-length", "")
        enc = low.get("x-goog-stored-content-encoding", "identity")
        if status != 200 or low.get("x-goog-generation") != gen or enc != "identity":
            return None
        if not (slen.isascii() and slen.isdigit() and int(slen) == len(body)):
            return None
        md5 = dict(p.strip().split("=", 1) for p in low.get("x-goog-hash", "").split(",") if "=" in p).get("md5")
        if not md5 or not hmac.compare_digest(md5, _md5_base64(body)):
            return None
        return _finalize_read(
            ref, body, ManagedArtifactObjectMetadata(ref.uri, len(body), f"gcs:{gen}", sha256=_sha256_hex(body))
        )

    def get_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str | None = None
    ) -> ManagedArtifactRead:
        """Read one exact current GCS generation via pinned JSON GET or metadata sandwich."""
        ref = parse_managed_uri(uri)
        if object_version is not None:
            _parse_gcs_object_version(object_version)
            if (exact := self._download_exact(ref, org_id, project_id, object_version)) is not None:
                return exact
        if (before := self.stat(ref.uri, org_id=org_id, project_id=project_id)) is None:
            raise FileNotFoundError("managed artifact object is absent")
        if object_version is not None and before.object_version != object_version:
            raise ManagedArtifactVersionMismatchError(
                "managed artifact object version does not match", current_metadata=before
            )

        def _recheck() -> ManagedArtifactObjectMetadata:
            try:
                cur = self.stat(ref.uri, org_id=org_id, project_id=project_id)
            except ManagedArtifactInventoryError:
                raise ManagedArtifactOperationInconclusiveError(
                    "GCS managed artifact read verification failed"
                ) from None
            if cur is None:
                raise FileNotFoundError("managed artifact object is absent") from None
            if cur.object_version != before.object_version:
                raise ManagedArtifactVersionMismatchError(
                    "managed artifact object changed while it was read", current_metadata=cur
                ) from None
            return cur

        payload: bytes | None = None
        with contextlib.suppress(Exception):
            done = self._run_gcloud(["gcloud", "storage", "cat", self._object_uri(ref, org_id, project_id)])
            if done.returncode == 0 and isinstance(done.stdout, bytes):
                payload = done.stdout
        if payload is None:
            _recheck()
            raise ManagedArtifactOperationInconclusiveError("GCS managed artifact read failed")
        _require(
            (after := _recheck()) == before,
            ManagedArtifactOperationInconclusiveError,
            "GCS returned inconsistent metadata for one object generation",
        )
        meta = ManagedArtifactObjectMetadata(
            after.uri, after.size_bytes, after.object_version, sha256=_sha256_hex(payload)
        )
        return _finalize_read(ref, payload, meta)

    def _matching_write(
        self, uri: str, payload: bytes, digest: str, org_id: str, project_id: str, created: bool | None
    ) -> ManagedArtifactWrite | None:
        for _ in range(3):
            if (cur := self.stat(uri, org_id=org_id, project_id=project_id)) is None:
                return None
            try:
                obs = self.get_versioned(uri, org_id=org_id, project_id=project_id, object_version=cur.object_version)
            except (FileNotFoundError, ManagedArtifactVersionMismatchError):
                continue
            if not _digest_matches(obs.metadata.size_bytes, obs.metadata.sha256, payload, digest):
                raise ManagedArtifactConflictError(
                    "managed object already contains different bytes", current_metadata=obs.metadata
                )
            return ManagedArtifactWrite(obs.metadata, created=created)
        raise ManagedArtifactWriteInconclusiveError("GCS managed artifact write verification was inconclusive")

    def put_versioned(self, uri: str, payload: bytes, *, org_id: str, project_id: str) -> ManagedArtifactWrite:
        """Conditionally create a GCS object and return its current generation."""
        ref = parse_managed_uri(uri)
        payload, digest = _validate_payload(ref, payload)
        if (existing := self._matching_write(ref.uri, payload, digest, org_id, project_id, False)) is not None:
            return existing
        authored: ManagedArtifactWrite | None = None
        if self._upload_transport is not None:
            succeeded, authored = self._upload_object(ref, payload, digest, org_id, project_id)
        else:
            obj_uri = self._object_uri(ref, org_id, project_id)
            succeeded = False
            with _temp_payload_file(payload) as (tmp, _), contextlib.suppress(Exception):
                cmd = ["gcloud", "storage", "cp", "--if-generation-match=0", str(tmp), obj_uri]
                succeeded = self._run_gcloud(cmd).returncode == 0
        if authored is not None:
            return authored
        try:
            obs = self._matching_write(ref.uri, payload, digest, org_id, project_id, True if succeeded else None)
        except ManagedArtifactConflictError:
            raise
        except (ManagedArtifactInventoryError, ManagedArtifactOperationInconclusiveError, OSError, ValueError):
            raise ManagedArtifactWriteInconclusiveError("GCS managed artifact write was inconclusive") from None
        if obs is None:
            raise ManagedArtifactWriteInconclusiveError("GCS managed artifact write was inconclusive")
        return obs

    def _upload_object(
        self, ref: ManagedArtifactRef, payload: bytes, digest: str, org_id: str, project_id: str
    ) -> tuple[bool, ManagedArtifactWrite | None]:
        obj_name = self._object_name(ref, org_id, project_id)
        q = {"uploadType": "media", "name": obj_name, "ifGenerationMatch": "0", "fields": "name,size,generation,md5Hash"}
        url = self._api_url(q, root=_GCS_UPLOAD_API_ROOT)
        assert self._upload_transport is not None
        try:
            ct = {"Content-Type": "application/octet-stream"}
            status, body = self._call_json_tx(self._upload_transport, url, "upload", extra=ct, content=payload)
        except Exception:
            return False, None
        if status != 200:
            return False, None
        try:
            decoded = self._decode_gcs_json(body)
            md5 = decoded.pop("md5Hash", None)
            _, meta = self._metadata_from_gcs_item(decoded, org_id, project_id, obj_name)
        except ManagedArtifactInventoryError:
            return True, None
        if not (
            isinstance(md5, str) and meta.size_bytes == len(payload) and hmac.compare_digest(md5, _md5_base64(payload))
        ):
            return True, None
        return True, ManagedArtifactWrite(
            ManagedArtifactObjectMetadata(meta.uri, meta.size_bytes, meta.object_version, sha256=digest), created=True
        )

    @staticmethod
    def _validate_gcs_name(name: str, desc: str) -> str:
        pfx = "GCS inventory returned an "
        _require(isinstance(name, str) and bool(name), ManagedArtifactInventoryError, f"{pfx}invalid {desc}")
        _encode_bounded(
            name, "utf-8", 1024, ManagedArtifactInventoryError, f"{pfx}invalid {desc}", f"{pfx}oversized {desc}"
        )
        return name

    def _scope_prefix(self, org_id: str, project_id: str) -> str:
        suffix = f"scopes/{storage_scope(org_id, project_id)}/"
        pfx = f"{self._root_object_prefix}/{suffix}" if self._root_object_prefix else suffix
        return self._validate_gcs_name(pfx, "scope prefix")

    def _object_name(self, ref: ManagedArtifactRef, org_id: str, project_id: str) -> str:
        parsed = urlsplit(self._object_uri(ref, org_id, project_id))
        if parsed.scheme != "gs" or parsed.netloc != self._bucket:
            raise ManagedArtifactInventoryError("managed artifact inventory object escaped its configured GCS bucket")
        return self._validate_gcs_name(parsed.path.lstrip("/"), "object name")

    def _reference_from_gcs_name(self, name: str, org_id: str, project_id: str) -> ManagedArtifactRef:
        name, prefix = self._validate_gcs_name(name, "object name"), self._scope_prefix(org_id, project_id)
        if not name.startswith(prefix):
            raise ManagedArtifactInventoryError("GCS inventory returned an object outside the requested scope prefix")
        if len(parts := name[len(prefix) :].split("/")) != 2:
            raise ManagedArtifactInventoryError("GCS inventory returned a non-canonical managed artifact path")
        try:
            kind = ManagedArtifactKind(parts[0])
        except ValueError:
            raise ManagedArtifactInventoryError("GCS inventory returned an unknown managed artifact kind") from None
        ref = _parse_stored_filename(kind, parts[1], gcs=True)
        if self._object_name(ref, org_id, project_id) != name:
            raise ManagedArtifactInventoryError("GCS inventory returned a non-canonical managed artifact path")
        return ref

    def _request_inventory_json(self, url: str, *, absent_on_not_found: bool = False) -> bytes | None:
        try:
            st, payload = self._call_json_tx(self._inventory_transport, url, "inventory", timeout_s=self._inv_timeout_s)
        except _GCSInventoryResponseTooLarge:
            raise ManagedArtifactInventoryError("GCS inventory response exceeded the bounded body size") from None
        except (TimeoutError, httpx.TimeoutException):
            raise ManagedArtifactInventoryError("GCS inventory request timed out") from None
        except ManagedArtifactInventoryError:
            raise
        except Exception:
            raise ManagedArtifactInventoryError("GCS inventory request failed") from None
        _require(100 <= st <= 599, ManagedArtifactInventoryError, "GCS inventory transport returned an invalid status")
        _require(
            len(payload) <= _MAX_GCS_BODY_BYTES,
            ManagedArtifactInventoryError,
            "GCS inventory response exceeded the bounded body size",
        )
        if absent_on_not_found and st == 404:
            return None
        _require(st == 200, ManagedArtifactInventoryError, f"GCS inventory request failed with HTTP status {st}")
        return payload

    @staticmethod
    def _decode_gcs_json(payload: bytes) -> dict[str, tp.Any]:
        def _unique(pairs: list[tuple[str, tp.Any]]) -> dict[str, tp.Any]:
            out: dict[str, tp.Any] = {}
            for k, v in pairs:
                _require(k not in out, ValueError, "duplicate JSON key")
                out[k] = v
            return out

        try:
            decoded = json.loads(
                payload.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_json_constant
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            raise ManagedArtifactInventoryError("GCS inventory returned malformed JSON") from None
        if not isinstance(decoded, dict):
            raise ManagedArtifactInventoryError("GCS inventory returned an invalid JSON document")
        return decoded

    def _metadata_from_gcs_item(
        self, item: tp.Any, org_id: str, project_id: str, expected_name: str | None = None
    ) -> tuple[str, ManagedArtifactObjectMetadata]:
        if not isinstance(item, dict) or set(item) != {"name", "size", "generation"}:
            raise ManagedArtifactInventoryError("GCS inventory returned an invalid object metadata document")
        name = self._validate_gcs_name(item["name"], "object name")
        if expected_name is not None and name != expected_name:
            raise ManagedArtifactInventoryError("GCS stat returned metadata for a different object")
        size = _parse_uint64(
            item["size"], "GCS inventory returned an invalid object size", 0, ManagedArtifactInventoryError
        )
        _parse_uint64(
            item["generation"], "GCS inventory returned an invalid object generation", 1, ManagedArtifactInventoryError
        )
        uri = self._reference_from_gcs_name(name, org_id, project_id).uri
        return name, ManagedArtifactObjectMetadata(uri, size, f"gcs:{item['generation']}")

    def _parse_gcs_list_page(
        self, payload: bytes, org_id: str, project_id: str, max_items: int
    ) -> tuple[list[tuple[str, ManagedArtifactObjectMetadata]], str | None]:
        decoded = self._decode_gcs_json(payload)
        if not set(decoded).issubset({"items", "nextPageToken"}):
            raise ManagedArtifactInventoryError("GCS inventory returned unexpected JSON fields")
        raw_items = decoded.get("items", [])
        if not isinstance(raw_items, list) or len(raw_items) > max_items:
            raise ManagedArtifactInventoryError("GCS inventory returned an invalid or unbounded object page")
        parsed: list[tuple[str, ManagedArtifactObjectMetadata]] = []
        for item in raw_items:
            name, meta = self._metadata_from_gcs_item(item, org_id, project_id)
            if parsed:
                _require(
                    name != parsed[-1][0], ManagedArtifactInventoryError, "GCS inventory returned duplicate object names"
                )
                _require(
                    name > parsed[-1][0],
                    ManagedArtifactInventoryError,
                    "GCS inventory returned objects out of lexical order",
                )
            parsed.append((name, meta))
        tok = (
            _validate_ascii_token(decoded["nextPageToken"], 16 * 1024, "GCS inventory returned an invalid page token")
            if "nextPageToken" in decoded
            else None
        )
        return parsed, tok

    def list_scope(
        self, *, org_id: str, project_id: str, cursor: str | None = None, limit: int = 1000
    ) -> ManagedArtifactInventoryPage:
        """Return the smallest logical URIs after ``cursor`` from the live GCS scope."""
        cursor = _validate_inventory_page_request(cursor, limit)
        maximum = MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE
        params = {
            "prefix": self._scope_prefix(org_id, project_id),
            "maxResults": str(maximum),
            "versions": "false",
            "softDeleted": "false",
            "projection": "noAcl",
            "fields": "items(name,size,generation),nextPageToken",
        }
        cands: list[ManagedArtifactObjectMetadata] = []
        prev_name: str | None = None
        seen: set[str] = set()
        for _ in range(32):
            payload = self._request_inventory_json(self._api_url(params))
            assert payload is not None
            parsed, next_token = self._parse_gcs_list_page(payload, org_id, project_id, maximum)
            if parsed and prev_name is not None and parsed[0][0] <= prev_name:
                raise ManagedArtifactInventoryError("GCS inventory page did not advance monotonically")
            if parsed:
                prev_name = parsed[-1][0]
            items = (*cands, *(m for _, m in parsed if cursor is None or m.uri > cursor))
            cands = heapq.nsmallest(limit + 1, items, key=lambda m: m.uri)
            if next_token is None:
                return _slice_page(cands, limit)
            _require(
                bool(parsed) and next_token not in seen,
                ManagedArtifactInventoryError,
                "GCS inventory page token did not advance",
            )
            seen.add(next_token)
            params["pageToken"] = next_token
        raise ManagedArtifactInventoryError("GCS inventory exhausted its bounded scan budget")

    def stat(self, uri: str, *, org_id: str, project_id: str) -> ManagedArtifactObjectMetadata | None:
        """GET metadata for exactly one current live GCS object."""
        ref = parse_managed_uri(uri)
        obj_name = self._object_name(ref, org_id, project_id)
        params = {"projection": "noAcl", "softDeleted": "false", "fields": "name,size,generation"}
        if (payload := self._request_inventory_json(self._api_url(params, obj_name), absent_on_not_found=True)) is None:
            return None
        return self._metadata_from_gcs_item(self._decode_gcs_json(payload), org_id, project_id, obj_name)[1]

    def delete_versioned(
        self, uri: str, *, org_id: str, project_id: str, object_version: str
    ) -> ManagedArtifactDeleteResult:
        """Delete only the supplied current GCS generation."""
        ref = parse_managed_uri(uri)
        gen = _parse_gcs_object_version(object_version)
        cmd = ["gcloud", "storage", "rm", f"--if-generation-match={gen}", self._object_uri(ref, org_id, project_id)]
        with contextlib.suppress(Exception):
            if self._run_gcloud(cmd).returncode == 0:
                return ManagedArtifactDeleteResult(ManagedArtifactDeleteStatus.DELETED)
        try:
            cur = self.stat(ref.uri, org_id=org_id, project_id=project_id)
        except (ManagedArtifactInventoryError, ManagedArtifactOperationInconclusiveError):
            raise ManagedArtifactDeleteInconclusiveError("GCS managed artifact deletion was inconclusive") from None
        if cur is None:
            return ManagedArtifactDeleteResult(ManagedArtifactDeleteStatus.ABSENT)
        if cur.object_version != object_version:
            try:
                ver = cur.object_version
                rep = self.get_versioned(ref.uri, org_id=org_id, project_id=project_id, object_version=ver)
            except (
                FileNotFoundError,
                ManagedArtifactInventoryError,
                ManagedArtifactOperationInconclusiveError,
                ManagedArtifactVersionMismatchError,
                OSError,
                ValueError,
            ):
                raise ManagedArtifactDeleteInconclusiveError("GCS managed artifact deletion was inconclusive") from None
            return ManagedArtifactDeleteResult(
                ManagedArtifactDeleteStatus.VERSION_MISMATCH, current_metadata=rep.metadata
            )
        raise ManagedArtifactDeleteInconclusiveError("GCS managed artifact deletion was inconclusive")


def managed_artifact_store_from_uri(uri: str) -> ManagedArtifactVersionedStore:
    """Create the version-aware managed backend selected by a server-owned root URI."""
    if uri.startswith("gs://"):
        return GCSManagedArtifactStore(uri)
    parsed = urlsplit(uri)
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost") or parsed.query or parsed.fragment:
            raise ValueError("file managed artifact URIs must be local paths without query or fragment")
        return LocalManagedArtifactStore(url2pathname(parsed.path))
    if parsed.scheme and not (len(parsed.scheme) == 1 and uri[1] == ":"):
        raise ValueError("managed artifact storage requires a gs:// URI, a file:// URI, or a local path")
    return LocalManagedArtifactStore(uri)


_ARTIFACT_REQUIRED_CLAIMS = frozenset("action expires_at issued_at kind object_id org_id project_id version".split())
_ARTIFACT_ALLOWED_CLAIM_SETS = frozenset({_ARTIFACT_REQUIRED_CLAIMS, _ARTIFACT_REQUIRED_CLAIMS | {"workload_id"}})


class ArtifactTokenSigner(KeyringTokenSigner):
    """Issue and verify scoped HMAC capabilities for managed object actions."""

    _VERSION = _TOKEN_VERSION
    _SECRET_NAME = "artifact token secret"
    _EMPTY_MATERIALS_MESSAGE = "artifact token signer has no verifiable signing material"

    def __init__(
        self,
        secret: bytes | CapabilityKeyring,
        *,
        default_ttl_seconds: int = 300,
        max_ttl_seconds: int = 3600,
        clock_skew_seconds: int = 0,
        clock: tp.Callable[[], float] = time.time,
    ):
        require_int(default_ttl_seconds, "default_ttl_seconds must be a positive integer")
        require_int(max_ttl_seconds, "max_ttl_seconds must be a positive integer")
        require_int(clock_skew_seconds, "clock_skew_seconds must be a non-negative integer", minimum=0)
        _require(default_ttl_seconds <= max_ttl_seconds, ValueError, "default_ttl_seconds cannot exceed max_ttl_seconds")
        super().__init__(secret, clock=clock)
        self._default_ttl = default_ttl_seconds
        self._max_ttl = max_ttl_seconds
        self._skew = clock_skew_seconds

    @staticmethod
    def _validate_request(
        action: tp.Any, uri: tp.Any, org_id: tp.Any, project_id: tp.Any, workload_id: tp.Any
    ) -> tuple[ArtifactAction, ManagedArtifactRef, str, str, str | None]:
        try:
            act = ArtifactAction(action)
        except ValueError as exc:
            raise ValueError("artifact action must be read or write") from exc
        org = _validate_scope_value(org_id, "org_id")
        proj = _validate_scope_value(project_id, "project_id")
        wl = None if workload_id is None else _validate_scope_value(workload_id, "workload_id", max_length=256)
        return act, parse_managed_uri(uri), org, proj, wl

    def issue(
        self,
        action: ArtifactAction | str,
        uri: str,
        *,
        org_id: str,
        project_id: str,
        workload_id: str | None = None,
        ttl_seconds: int | None = None,
        expires: bool = True,
    ) -> str:
        """Issue a URL-safe token bound to one action, object, and tenant."""
        act, ref, org_id, project_id, workload_id = self._validate_request(action, uri, org_id, project_id, workload_id)
        issued_at = int(self._clock())
        if expires:
            ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
            msg = f"ttl_seconds must be an integer between 1 and {self._max_ttl}"
            _require(require_int(ttl, msg) <= self._max_ttl, ValueError, msg)
            expires_at: int | None = issued_at + ttl
        else:
            _require(ttl_seconds is None, ValueError, "non-expiring artifact tokens do not accept ttl_seconds")
            if act is not ArtifactAction.WRITE or workload_id is None:
                raise ValueError("non-expiring artifact tokens require a workload-bound write action")
            expires_at = None
        payload: dict[str, tp.Any] = {
            "action": act.value,
            "expires_at": expires_at,
            "issued_at": issued_at,
            "version": 1,
        }
        payload.update({"kind": ref.kind.value, "object_id": ref.object_id, "org_id": org_id, "project_id": project_id})
        if workload_id is not None:
            payload["workload_id"] = workload_id
        return self._sign_claims(payload)

    def verify(
        self,
        token: str,
        action: ArtifactAction | str,
        uri: str,
        *,
        org_id: str,
        project_id: str,
        workload_id: str | None = None,
    ) -> ArtifactTokenClaims:
        """Verify signature, expiry, and the complete expected request scope."""
        bad = "invalid artifact transfer token"
        act, ref, org_id, project_id, workload_id = self._validate_request(action, uri, org_id, project_id, workload_id)
        try:
            payload = self._verify_keyring(token)
        except InvalidCapabilityToken as exc:
            raise InvalidArtifactToken(bad) from exc
        if not isinstance(payload, dict) or frozenset(payload) not in _ARTIFACT_ALLOWED_CLAIM_SETS:
            raise InvalidArtifactToken(bad)
        try:
            if not isinstance(k_raw := payload["kind"], str) or not isinstance(o_raw := payload["object_id"], str):
                raise TypeError
            c_act, c_ref, c_org, c_proj, c_wl = self._validate_request(
                payload["action"],
                f"eyvan://{k_raw}/{o_raw}",
                payload["org_id"],
                payload["project_id"],
                payload.get("workload_id"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidArtifactToken(bad) from exc
        _require(not isinstance(ver := payload.get("version"), bool) and ver == 1, InvalidArtifactToken, bad)
        issued_at = require_int(payload.get("issued_at"), bad, minimum=None, error_cls=InvalidArtifactToken)
        if (raw_exp := payload.get("expires_at")) is None:
            _require(c_act is ArtifactAction.WRITE and c_wl is not None, InvalidArtifactToken, bad)
            expires_at: int | None = None
        else:
            expires_at = require_int(raw_exp, bad, minimum=None, error_cls=InvalidArtifactToken)
            _require(0 < expires_at - issued_at <= self._max_ttl, InvalidArtifactToken, bad)
        now = int(self._clock())
        _require(issued_at <= now + self._skew, InvalidArtifactToken, bad)
        if expires_at is not None and expires_at <= now - self._skew:
            raise ExpiredArtifactToken("artifact transfer token has expired")
        wl_ok = (
            c_wl is workload_id if (c_wl is None or workload_id is None) else constant_time_text_equal(c_wl, workload_id)
        )
        pairs = ((c_ref.object_id, ref.object_id), (c_org, org_id), (c_proj, project_id))
        same = all(constant_time_text_equal(a, b) for a, b in pairs)
        if not (c_act is act and c_ref.kind is ref.kind and wl_ok and same):
            raise InvalidArtifactToken("artifact transfer token scope does not match request")
        return ArtifactTokenClaims(c_act, c_ref, c_org, c_proj, issued_at, expires_at, c_wl)


__all__ = (
    "MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE",
    "ArtifactAction",
    "ArtifactTokenClaims",
    "ArtifactTokenSigner",
    "CommandRunner",
    "ExpiredArtifactToken",
    "GCSManagedArtifactStore",
    "InvalidArtifactToken",
    "InvalidManagedArtifactURI",
    "LocalManagedArtifactStore",
    "ManagedArtifactConflictError",
    "ManagedArtifactDeleteInconclusiveError",
    "ManagedArtifactDeleteResult",
    "ManagedArtifactDeleteStatus",
    "ManagedArtifactInventoryError",
    "ManagedArtifactInventoryPage",
    "ManagedArtifactInventoryStore",
    "ManagedArtifactKind",
    "ManagedArtifactObjectMetadata",
    "ManagedArtifactOperationInconclusiveError",
    "ManagedArtifactRead",
    "ManagedArtifactRef",
    "ManagedArtifactStore",
    "ManagedArtifactVersionMismatchError",
    "ManagedArtifactVersionedStore",
    "ManagedArtifactWrite",
    "ManagedArtifactWriteInconclusiveError",
    "callable_uri",
    "is_managed_uri",
    "managed_artifact_store_from_uri",
    "parse_managed_uri",
    "result_uri",
    "storage_scope",
)
