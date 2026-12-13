# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Content-addressed storage for trusted Eyvan callable and workspace artifacts."""

from __future__ import annotations

import os
import subprocess
import threading
import typing as tp
import weakref
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import httpx

from eyvan._internal.subprocess_env import provider_cli_env
from eyvan._internal.workspace import create_private_directory
from eyvan.artifacts.managed import (
    _GCS_ACCESS_TOKEN_REUSE_SECONDS,
    _GCS_JSON_API_ROOT,
    _GCS_UPLOAD_API_ROOT,
    _RESULT_ID,
    _GcsTokenCache,
    _md5_base64,
    _sha256_hex,
    _temp_payload_file,
)
from eyvan.artifacts.managed import result_uri as managed_result_uri
from eyvan.worker.runtime.callables import CallableArtifact

_STDERR_LIMIT = 2000
_GCS_STAT_FIELDS = "name,size,md5Hash"
_GCS_CLI_FALLBACK = frozenset({401, 403, 408, 429})
_GCS_HTTP_TIMEOUT_S = 120.0


@dataclass(frozen=True, slots=True)
class StoredCallableArtifact:
    """Immutable reference to a serialized callable in durable storage."""

    uri: str
    sha256: str
    python: str
    format_version: int
    signature: str | None = None


class ArtifactStore(tp.Protocol):
    """Storage boundary used by callable submission and result retrieval."""

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact: ...
    def put_workspace(self, payload: bytes, sha256: str) -> str: ...
    def read(self, uri: str) -> bytes: ...
    def allocate_result_uri(self, invocation_id: str) -> str: ...


class CommandRunner(tp.Protocol):
    """Injectable subprocess boundary for GCS operations."""

    def __call__(
        self, args: tp.Sequence[str], *, check: bool, capture_output: bool
    ) -> subprocess.CompletedProcess[bytes]: ...


class ManagedArtifactClient(tp.Protocol):
    """Authenticated SDK operations used by the default managed store."""

    def upload_managed_callable(
        self, artifact: CallableArtifact, *, org_id: str, project_id: str
    ) -> StoredCallableArtifact: ...
    def upload_managed_workspace(self, payload: bytes, sha256: str, *, org_id: str, project_id: str) -> str: ...
    def read_managed_artifact(self, uri: str, *, org_id: str, project_id: str) -> bytes: ...


class GcsCommandError(RuntimeError):
    """Raised when a ``gcloud`` command or GCS HTTPS request fails."""


def _truncate(text: str) -> str:
    return f"{text[:_STDERR_LIMIT]}… [truncated]" if len(text) > _STDERR_LIMIT else text


def _gcloud_checked(runner: CommandRunner, args: tp.Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        return runner(args, check=True, capture_output=True)
    except subprocess.CalledProcessError as err:
        stderr = _truncate((err.stderr or b"").decode("utf-8", "replace").strip())
        tail = f": {stderr}" if stderr else " and printed nothing to stderr"
        raise GcsCommandError(f"'{' '.join(args)}' failed with exit status {err.returncode}{tail}") from err


def _default_gcloud_runner(
    args: tp.Sequence[str], *, check: bool, capture_output: bool
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, check=check, capture_output=capture_output, env=provider_cli_env())


def _mint_gcloud_access_token() -> str | None:
    try:
        res = _default_gcloud_runner(["gcloud", "auth", "print-access-token"], check=False, capture_output=True)
    except OSError:
        return None
    return (res.stdout or b"").decode("utf-8", "replace").strip() or None if res.returncode == 0 else None


_PROCESS_GCS_TOKEN_CACHE = _GcsTokenCache(_mint_gcloud_access_token, ttl_s=_GCS_ACCESS_TOKEN_REUSE_SECONDS)


def _validate_digest(payload: bytes, sha256: str, label: str) -> None:
    if not isinstance(payload, bytes):
        raise TypeError(f"{label} payload must be bytes")
    if _sha256_hex(payload) != sha256:
        raise ValueError(f"{label} digest does not match its payload")


def _validate_invocation_id(invocation_id: str) -> None:
    if not _RESULT_ID.fullmatch(invocation_id):
        raise ValueError("invocation_id must contain only letters, digits, dots, underscores, or hyphens")


def _local_path(value: str | os.PathLike[str]) -> Path:
    if not (raw := os.fspath(value)).startswith("file://"):
        return Path(raw).expanduser()
    parsed = urlparse(raw)
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError("local artifact file URIs cannot name a remote host")
    return Path(unquote(parsed.path))


def _gcs_urls(uri: str) -> tuple[str, str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "gs" or not parsed.netloc or not (obj := parsed.path.lstrip("/")):
        raise ValueError("GCS artifact URI must be a complete gs://bucket/object path")
    qb = quote(parsed.netloc, safe="")
    return f"{_GCS_JSON_API_ROOT}/b/{qb}/o/{quote(obj, safe='')}", f"{_GCS_UPLOAD_API_ROOT}/b/{qb}/o", obj


def _json_or_none(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return None


def _raise_gcs_http_error(method: str, uri: str, response: httpx.Response) -> tp.NoReturn:
    body = _json_or_none(response)
    err = body.get("error") if isinstance(body, dict) else None
    msg = err.get("message") if isinstance(err, dict) else None
    detail = msg.strip()[:_STDERR_LIMIT] if isinstance(msg, str) and msg.strip() else _truncate(response.text.strip())
    raise GcsCommandError(
        f"'GCS {method} {uri}' failed with HTTP {response.status_code}{f': {detail}' if detail else ''}"
    )


class _DigestStoreMixin:
    def _put_digest_uri(self, payload: bytes, sha256: str, kind: str, extension: str) -> str:
        raise NotImplementedError

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact:
        """Persist ``artifact`` without replacing an existing digest object."""
        _validate_digest(artifact.payload, artifact.sha256, "callable artifact")
        uri = self._put_digest_uri(artifact.payload, artifact.sha256, "callables", ".pkl")
        return StoredCallableArtifact(uri, artifact.sha256, artifact.python, artifact.format_version, artifact.signature)

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        """Persist a workspace bundle and return its content-addressed URI."""
        _validate_digest(payload, sha256, "workspace bundle")
        return self._put_digest_uri(payload, sha256, "workspaces", ".tar.gz")


class LocalArtifactStore(_DigestStoreMixin):
    """Content-addressed artifact store rooted in a local directory."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = _local_path(root).resolve()

    def _put_digest_uri(self, payload: bytes, sha256: str, kind: str, extension: str) -> str:
        target = self.root / kind / f"{sha256}{extension}"
        create_private_directory(target.parent)
        if not target.exists():
            with _temp_payload_file(payload, directory=target.parent) as (tmp, st):
                try:
                    os.link(tmp, target)
                except FileExistsError:
                    pass
                else:
                    cur = target.lstat()
                    cur_id = (cur.st_dev, cur.st_ino, cur.st_size, cur.st_mtime_ns)
                    if cur_id == (st.st_dev, st.st_ino, len(payload), st.st_mtime_ns):
                        return target.as_uri()
        if _sha256_hex(target.read_bytes()) != sha256:
            raise ValueError(f"stored {kind} artifact at {target} has an invalid digest")
        return target.as_uri()

    def read(self, uri: str) -> bytes:
        """Read bytes from a local path or file URI confined to the store root."""
        if uri.startswith("gs://"):
            raise ValueError("LocalArtifactStore cannot read GCS URIs")
        if not (path := _local_path(uri).resolve()).is_relative_to(self.root):
            raise ValueError(f"local artifact read {uri!r} escapes the store root {self.root}")
        return path.read_bytes()

    def allocate_result_uri(self, invocation_id: str) -> str:
        """Return the invocation's unique local result-manifest URI."""
        _validate_invocation_id(invocation_id)
        results = self.root / "results"
        create_private_directory(results)
        return (results / f"{invocation_id}.result").as_uri()


class GCSArtifactStore(_DigestStoreMixin):
    """Content-addressed artifact store backed by GCS JSON API with ``gcloud storage`` fallback."""

    def __init__(
        self,
        root_uri: str,
        *,
        runner: CommandRunner | None = None,
        token_source: tp.Callable[[], str | None] | None = None,
        http_client: httpx.Client | None = None,
    ):
        root_uri = root_uri.rstrip("/")
        parsed = urlparse(root_uri)
        if parsed.scheme != "gs" or not parsed.netloc:
            raise ValueError("GCS artifact storage requires a gs://bucket[/prefix] URI")
        self.root_uri = root_uri
        self._explicit_runner = runner is not None
        self._runner = _default_gcloud_runner if runner is None else runner
        self._token_cache = _PROCESS_GCS_TOKEN_CACHE if token_source is None else _GcsTokenCache(token_source)
        self._owns_http_client = http_client is None
        self._http_client = http_client
        self._http_finalizer: weakref.finalize | None = None
        self._http_lock = threading.Lock()

    def _client(self) -> httpx.Client:
        if self._http_client is None:
            with self._http_lock:
                if self._http_client is None:
                    client = httpx.Client(timeout=httpx.Timeout(_GCS_HTTP_TIMEOUT_S), follow_redirects=False)
                    self._http_client = client
                    self._http_finalizer = weakref.finalize(self, client.close)
        return self._http_client

    def close(self) -> None:
        """Close any internally owned HTTPS connection pool."""
        if not self._owns_http_client:
            return
        with self._http_lock:
            client, self._http_client = self._http_client, None
            fin, self._http_finalizer = self._http_finalizer, None
        if fin is not None:
            fin.detach()
        if client is not None:
            client.close()

    def __enter__(self) -> GCSArtifactStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _request_http(self, method: str, url: str, **kw: tp.Any) -> httpx.Response | None:
        client = self._client()
        base = dict(kw.pop("headers", None) or ())
        resp: httpx.Response | None = None
        for refresh in (False, True):
            if not (token := self._token_cache.get(refresh=refresh)):
                break
            resp = client.request(method, url, headers={**base, "Authorization": f"Bearer {token}"}, **kw)
            if resp.status_code != 401:
                break
        return None if (resp is None or resp.status_code in _GCS_CLI_FALLBACK or resp.status_code >= 500) else resp

    def _verify_stored_digest(self, uri: str, sha256: str, kind: str) -> None:
        if _sha256_hex(self.read(uri)) != sha256:
            raise ValueError(f"stored {kind} artifact at {uri} has an invalid digest")

    def _verify_remote_metadata(self, meta: object, uri: str, payload: bytes, sha256: str, kind: str) -> None:
        if not isinstance(meta, dict):
            return self._verify_stored_digest(uri, sha256, kind)
        size = meta.get("size")
        md5 = meta.get("md5Hash")
        bad_size = size is not None and str(size) != str(len(payload))
        if bad_size or (isinstance(md5, str) and md5 and md5 != _md5_base64(payload)):
            raise ValueError(f"stored {kind} artifact at {uri} has an invalid digest")
        if not isinstance(md5, str) or not md5:
            self._verify_stored_digest(uri, sha256, kind)

    def _put_http(self, payload: bytes, sha256: str, kind: str, uri: str) -> bool:
        obj_url, upload_url, obj = _gcs_urls(uri)

        def _stat(*, allow_404: bool = False) -> bool | None:
            if (resp := self._request_http("GET", obj_url, params={"fields": _GCS_STAT_FIELDS})) is None:
                return None
            if resp.status_code == 200:
                self._verify_remote_metadata(_json_or_none(resp), uri, payload, sha256, kind)
                return True
            if allow_404 and resp.status_code == 404:
                return False
            _raise_gcs_http_error("GET", uri, resp)

        if (stat_ok := _stat(allow_404=True)) is not False:
            return bool(stat_ok)
        q = {"uploadType": "media", "name": obj, "ifGenerationMatch": "0", "fields": _GCS_STAT_FIELDS}
        hdrs = {"Content-Type": "application/octet-stream"}
        if (up := self._request_http("POST", upload_url, params=q, headers=hdrs, content=payload)) is None:
            return False
        if up.status_code in {200, 201}:
            self._verify_remote_metadata(_json_or_none(up), uri, payload, sha256, kind)
            return True
        if up.status_code == 412:
            return bool(_stat())
        _raise_gcs_http_error("POST", uri, up)

    def _put_digest_uri(self, payload: bytes, sha256: str, kind: str, extension: str) -> str:
        uri = f"{self.root_uri}/{kind}/{sha256}{extension}"
        if not self._explicit_runner:
            try:
                if self._put_http(payload, sha256, kind, uri):
                    return uri
            except httpx.HTTPError:
                pass
        desc = ["gcloud", "storage", "objects", "describe", uri]
        if self._runner(desc, check=False, capture_output=True).returncode == 0:
            self._verify_stored_digest(uri, sha256, kind)
            return uri
        with _temp_payload_file(payload) as (tmp, _):
            try:
                _gcloud_checked(self._runner, ["gcloud", "storage", "cp", "--no-clobber", str(tmp), uri])
            except GcsCommandError as error:
                if "HTTPError 412" not in str(error):
                    raise
                self._verify_stored_digest(uri, sha256, kind)
        return uri

    def read(self, uri: str) -> bytes:
        """Read an object over the GCS JSON API, falling back to ``gcloud storage cat``."""
        if not uri.startswith("gs://"):
            raise ValueError("GCSArtifactStore can only read gs:// URIs")
        if not self._explicit_runner:
            try:
                resp = self._request_http("GET", _gcs_urls(uri)[0], params={"alt": "media"})
            except httpx.HTTPError:
                resp = None
            if resp is not None:
                if resp.status_code == 200:
                    return resp.content
                _raise_gcs_http_error("GET", uri, resp)
        return _gcloud_checked(self._runner, ["gcloud", "storage", "cat", uri]).stdout

    def allocate_result_uri(self, invocation_id: str) -> str:
        """Return the invocation's unique GCS result-manifest URI."""
        _validate_invocation_id(invocation_id)
        return f"{self.root_uri}/results/{invocation_id}.result"


class EyvanManagedArtifactStore:
    """Default artifact store proxied through the authenticated Eyvan API."""

    def __init__(self, client: ManagedArtifactClient, *, org_id: str, project_id: str):
        self.client = client
        self.org_id = org_id
        self.project_id = project_id

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact:
        _validate_digest(artifact.payload, artifact.sha256, "callable artifact")
        return self.client.upload_managed_callable(artifact, org_id=self.org_id, project_id=self.project_id)

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        _validate_digest(payload, sha256, "workspace bundle")
        return self.client.upload_managed_workspace(payload, sha256, org_id=self.org_id, project_id=self.project_id)

    def read(self, uri: str) -> bytes:
        return self.client.read_managed_artifact(uri, org_id=self.org_id, project_id=self.project_id)

    def allocate_result_uri(self, invocation_id: str) -> str:
        _validate_invocation_id(invocation_id)
        return managed_result_uri(invocation_id)


def artifact_store_from_uri(uri: str) -> ArtifactStore:
    """Create the native artifact store selected by ``uri``."""
    return GCSArtifactStore(uri) if uri.startswith("gs://") else LocalArtifactStore(uri)
