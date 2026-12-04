# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Content-addressed storage for trusted Eyvan callable artifacts."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
import typing as tp
import weakref
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import httpx

from eyvan._internal.subprocess_env import provider_cli_env
from eyvan._internal.workspace import create_private_directory
from eyvan.artifacts.managed import result_uri as managed_result_uri
from eyvan.worker.runtime.callables import CallableArtifact

_RESULT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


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

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact:
        """Store a callable once under its digest and return its reference."""

        ...

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        """Store a workspace bundle once under its digest and return its URI."""

        ...

    def read(self, uri: str) -> bytes:
        """Read an artifact or result manifest from ``uri``."""

        ...

    def allocate_result_uri(self, invocation_id: str) -> str:
        """Allocate a unique result-manifest URI for an invocation."""

        ...


class CommandRunner(tp.Protocol):
    """Injectable subprocess boundary for GCS operations."""

    def __call__(
        self,
        args: tp.Sequence[str],
        *,
        check: bool,
        capture_output: bool,
    ) -> subprocess.CompletedProcess[bytes]: ...


class GcsCommandError(RuntimeError):
    """A ``gcloud`` invocation failed, reporting what the CLI itself said.

    ``subprocess`` captures the CLI's stderr and then buries it inside
    ``CalledProcessError``, so a traceback shows an exit status and nothing
    else. A user submitting a workload has then lost the only sentence that
    named the fault -- credentials, quota, network, a bucket that is gone --
    and what was a one-line answer becomes an investigation. The command and
    its stderr travel with this error instead, so the next failure names
    itself.
    """


#: How much of a CLI's stderr an error carries. Enough for any gcloud
#: diagnostic, short enough that a traceback stays readable.
_COMMAND_ERROR_STDERR_LIMIT = 2000


def _gcs_command_error(
    args: tp.Sequence[str],
    returncode: int,
    stderr: str,
) -> GcsCommandError:
    """Build the error that names the command and its own failure reason."""

    if len(stderr) > _COMMAND_ERROR_STDERR_LIMIT:
        stderr = f"{stderr[:_COMMAND_ERROR_STDERR_LIMIT]}… [truncated]"
    return GcsCommandError(
        f"'{' '.join(args)}' failed with exit status {returncode}"
        + (f": {stderr}" if stderr else " and printed nothing to stderr")
    )


def _gcloud_checked(
    runner: CommandRunner,
    args: tp.Sequence[str],
) -> subprocess.CompletedProcess[bytes]:
    """Run one ``gcloud`` command, refusing to swallow its failure reason."""

    try:
        return runner(args, check=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        stderr = (error.stderr or b"").decode("utf-8", "replace").strip()
        raise _gcs_command_error(args, error.returncode, stderr) from error


def _default_gcloud_runner(
    args: tp.Sequence[str],
    *,
    check: bool,
    capture_output: bool,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``gcloud`` without the caller's Python interpreter steering.

    The default used to be a bare ``subprocess.run``, which leaked a submitting
    process's ``PYTHONPATH`` into gcloud's own interpreter; see
    ``eyvan._internal.subprocess_env``.
    """

    return subprocess.run(args, check=check, capture_output=capture_output, env=provider_cli_env())


class ManagedArtifactClient(tp.Protocol):
    """Authenticated SDK operations used by the default managed store."""

    def upload_managed_callable(
        self,
        artifact: CallableArtifact,
        *,
        org_id: str,
        project_id: str,
    ) -> StoredCallableArtifact: ...

    def upload_managed_workspace(
        self,
        payload: bytes,
        sha256: str,
        *,
        org_id: str,
        project_id: str,
    ) -> str: ...

    def read_managed_artifact(self, uri: str, *, org_id: str, project_id: str) -> bytes: ...


def _validate_artifact(artifact: CallableArtifact) -> None:
    digest = hashlib.sha256(artifact.payload).hexdigest()
    if digest != artifact.sha256:
        raise ValueError("callable artifact digest does not match its payload")


def _validate_workspace(payload: bytes, sha256: str) -> None:
    if not isinstance(payload, bytes):
        raise TypeError("workspace bundle payload must be bytes")
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("workspace bundle digest does not match its payload")


def _validate_invocation_id(invocation_id: str) -> None:
    if not _RESULT_ID.fullmatch(invocation_id):
        raise ValueError("invocation_id must contain only letters, digits, dots, underscores, or hyphens")


def _stored(uri: str, artifact: CallableArtifact) -> StoredCallableArtifact:
    return StoredCallableArtifact(
        uri=uri,
        sha256=artifact.sha256,
        python=artifact.python,
        format_version=artifact.format_version,
        signature=artifact.signature,
    )


def _local_path(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        if parsed.netloc not in {"", "localhost"}:
            raise ValueError("local artifact file URIs cannot name a remote host")
        return Path(unquote(parsed.path))
    return Path(raw).expanduser()


class LocalArtifactStore:
    """Content-addressed artifact store rooted in a local directory."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = _local_path(root).resolve()

    def _put_digest_object(self, payload: bytes, sha256: str, *, kind: str, extension: str) -> Path:
        """Write one immutable digest-named object and re-verify what landed."""

        target = self.root / kind / f"{sha256}{extension}"
        create_private_directory(target.parent)
        if not target.exists():
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                    temporary.write(payload)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                    temporary_path = Path(temporary.name)
                try:
                    os.link(temporary_path, target)
                except FileExistsError:
                    pass
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"stored {kind} artifact at {target} has an invalid digest")
        return target

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact:
        """Persist ``artifact`` without replacing an existing digest object."""

        _validate_artifact(artifact)
        target = self._put_digest_object(artifact.payload, artifact.sha256, kind="callables", extension=".pkl")
        return _stored(target.as_uri(), artifact)

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        """Persist a workspace bundle and return its content-addressed URI."""

        _validate_workspace(payload, sha256)
        return self._put_digest_object(payload, sha256, kind="workspaces", extension=".tar.gz").as_uri()

    def read(self, uri: str) -> bytes:
        """Read bytes from a local path or file URI confined to the store root."""

        if uri.startswith("gs://"):
            raise ValueError("LocalArtifactStore cannot read GCS URIs")
        path = _local_path(uri).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"local artifact read {uri!r} escapes the store root {self.root}")
        return path.read_bytes()

    def allocate_result_uri(self, invocation_id: str) -> str:
        """Return the invocation's unique local result-manifest URI."""

        _validate_invocation_id(invocation_id)
        results = self.root / "results"
        create_private_directory(results)
        return (results / f"{invocation_id}.result").as_uri()


_GCS_JSON_API_ROOT = "https://storage.googleapis.com/storage/v1"
_GCS_UPLOAD_API_ROOT = "https://storage.googleapis.com/upload/storage/v1"
_GCS_STAT_FIELDS = "name,size,md5Hash"
#: HTTP statuses where direct JSON API should fall back to ``gcloud storage``
#: (for example: IAM/quota-project/ADC differences, throttling, or transient
#: backend errors where ``gcloud storage`` applies its own retries and auth).
_GCS_CLI_FALLBACK_STATUSES = frozenset({401, 403, 408, 429})
#: Reuse one minted bearer token across puts/reads inside a short window; a 401
#: drops and refreshes it immediately.
_GCS_TOKEN_TTL_S = 300.0
_GCS_HTTP_TIMEOUT_S = 120.0


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/path/to/object`` into ``(bucket, object_name)``."""

    parsed = urlparse(uri)
    object_name = parsed.path.lstrip("/")
    if parsed.scheme != "gs" or not parsed.netloc or not object_name:
        raise ValueError("GCS artifact URI must be a complete gs://bucket/object path")
    return parsed.netloc, object_name


def _mint_gcloud_access_token() -> str | None:
    """Mint one bearer token via ``gcloud auth print-access-token``, or ``None`` if unavailable."""

    try:
        result = _default_gcloud_runner(
            ["gcloud", "auth", "print-access-token"],
            check=False,
            capture_output=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    token = (result.stdout or b"").decode("utf-8", "replace").strip()
    return token or None


class _GcsTokenCache:
    """Thread-safe short-lived cache for ambient GCS bearer tokens."""

    def __init__(self, source: tp.Callable[[], str | None], *, ttl_s: float = _GCS_TOKEN_TTL_S) -> None:
        self._source = source
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at: float = 0.0

    def get(self, *, refresh: bool = False) -> str | None:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._token is not None and now < self._expires_at:
                return self._token
            token = self._source()
            if token:
                self._token = token
                self._expires_at = time.monotonic() + self._ttl_s
                return token
            self._token = None
            self._expires_at = 0.0
            return None


_PROCESS_GCS_TOKEN_CACHE = _GcsTokenCache(_mint_gcloud_access_token)


def _json_or_none(response: httpx.Response) -> object:
    """Decode one JSON response body, returning ``None`` when it is not valid JSON."""

    try:
        return response.json()
    except ValueError:
        return None


def _gcs_http_error_detail(response: httpx.Response) -> str:
    """Extract a concise diagnostic from a GCS JSON API error body."""

    payload = _json_or_none(response)
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"].strip():
            return error["message"].strip()[:_COMMAND_ERROR_STDERR_LIMIT]
    text = response.text.strip()
    if len(text) > _COMMAND_ERROR_STDERR_LIMIT:
        text = f"{text[:_COMMAND_ERROR_STDERR_LIMIT]}… [truncated]"
    return text


class GCSArtifactStore:
    """Content-addressed artifact store backed by GCS JSON API with ``gcloud storage`` fallback.

    Direct HTTPS reuses one short-lived bearer token and TLS session across
    callable upload, workspace checks, and result download instead of spawning
    multiple cold ``gcloud storage`` CLI processes. When a custom ``runner`` is
    injected (for tests) or when a bearer token cannot be minted, operations
    fall back transparently to ``gcloud storage``.
    """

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
        if self._http_client is not None:
            return self._http_client
        with self._http_lock:
            if self._http_client is None:
                client = httpx.Client(timeout=httpx.Timeout(_GCS_HTTP_TIMEOUT_S), follow_redirects=False)
                self._http_client = client
                self._http_finalizer = weakref.finalize(self, client.close)
            return self._http_client

    def close(self) -> None:
        """Close any internally owned HTTPS connection pool without closing caller-supplied clients."""

        if not self._owns_http_client:
            return
        with self._http_lock:
            client, self._http_client = self._http_client, None
            finalizer, self._http_finalizer = self._http_finalizer, None
        if finalizer is not None:
            finalizer.detach()
        if client is not None:
            client.close()

    def __enter__(self) -> GCSArtifactStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _use_http(self) -> bool:
        return not self._explicit_runner

    def _request_http(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
    ) -> httpx.Response | None:
        """Issue one authenticated GCS HTTPS request, refreshing the token once on 401.

        Returns ``None`` when no bearer token can be minted, or when GCS
        returns a status better handled by ``gcloud storage`` fallback (401
        after refresh, 403, 408, 429, or 5xx).
        """

        token = self._token_cache.get()
        if not token:
            return None
        client = self._client()
        base_headers = dict(headers) if headers else {}
        response = client.request(
            method,
            url,
            params=params,
            headers={**base_headers, "Authorization": f"Bearer {token}"},
            content=content,
        )
        if response.status_code == 401:
            refreshed = self._token_cache.get(refresh=True)
            if refreshed:
                response = client.request(
                    method,
                    url,
                    params=params,
                    headers={**base_headers, "Authorization": f"Bearer {refreshed}"},
                    content=content,
                )
        if response.status_code in _GCS_CLI_FALLBACK_STATUSES or response.status_code >= 500:
            return None
        return response

    def _verify_stored_digest(self, uri: str, sha256: str, *, kind: str) -> None:
        """Re-hash a stored digest-named object; a foreign one is rejected."""

        if hashlib.sha256(self.read(uri)).hexdigest() != sha256:
            raise ValueError(f"stored {kind} artifact at {uri} has an invalid digest")

    def _verify_remote_metadata(
        self,
        metadata: object,
        *,
        uri: str,
        payload: bytes,
        sha256: str,
        kind: str,
    ) -> None:
        """Verify GCS object size and MD5 hash without re-downloading large bundles.

        Falls back to a full SHA-256 read if the object carries no MD5 (for
        example, a composite GCS object).
        """

        if not isinstance(metadata, dict):
            self._verify_stored_digest(uri, sha256, kind=kind)
            return
        remote_size = metadata.get("size")
        remote_md5 = metadata.get("md5Hash")
        if remote_size is not None and str(remote_size) != str(len(payload)):
            raise ValueError(f"stored {kind} artifact at {uri} has an invalid digest")
        if not isinstance(remote_md5, str) or not remote_md5:
            self._verify_stored_digest(uri, sha256, kind=kind)
            return
        expected_md5 = base64.b64encode(hashlib.md5(payload).digest()).decode("ascii")
        if remote_md5 != expected_md5:
            raise ValueError(f"stored {kind} artifact at {uri} has an invalid digest")

    def _put_digest_object_http(self, payload: bytes, sha256: str, *, kind: str, uri: str) -> bool:
        """Upload ``payload`` over the GCS JSON API; returns ``False`` when falling back to CLI."""

        bucket, object_name = _split_gcs_uri(uri)
        quoted_bucket = quote(bucket, safe="")
        object_url = f"{_GCS_JSON_API_ROOT}/b/{quoted_bucket}/o/{quote(object_name, safe='')}"
        stat_response = self._request_http("GET", object_url, params={"fields": _GCS_STAT_FIELDS})
        if stat_response is None:
            return False
        if stat_response.status_code == 200:
            self._verify_remote_metadata(
                _json_or_none(stat_response), uri=uri, payload=payload, sha256=sha256, kind=kind
            )
            return True
        if stat_response.status_code != 404:
            detail = _gcs_http_error_detail(stat_response)
            raise GcsCommandError(
                f"'GCS GET {uri}' failed with HTTP {stat_response.status_code}" + (f": {detail}" if detail else "")
            )

        upload_url = f"{_GCS_UPLOAD_API_ROOT}/b/{quoted_bucket}/o"
        upload_response = self._request_http(
            "POST",
            upload_url,
            params={
                "uploadType": "media",
                "name": object_name,
                "ifGenerationMatch": "0",
                "fields": _GCS_STAT_FIELDS,
            },
            headers={"Content-Type": "application/octet-stream"},
            content=payload,
        )
        if upload_response is None:
            return False
        if upload_response.status_code in {200, 201}:
            self._verify_remote_metadata(
                _json_or_none(upload_response), uri=uri, payload=payload, sha256=sha256, kind=kind
            )
            return True
        if upload_response.status_code == 412:
            # A concurrent submitter landed the same digest first; verify what won.
            retry_stat = self._request_http("GET", object_url, params={"fields": _GCS_STAT_FIELDS})
            if retry_stat is None:
                return False
            if retry_stat.status_code == 200:
                self._verify_remote_metadata(
                    _json_or_none(retry_stat), uri=uri, payload=payload, sha256=sha256, kind=kind
                )
                return True
            detail = _gcs_http_error_detail(retry_stat)
            raise GcsCommandError(
                f"'GCS GET {uri}' failed with HTTP {retry_stat.status_code}" + (f": {detail}" if detail else "")
            )
        detail = _gcs_http_error_detail(upload_response)
        raise GcsCommandError(
            f"'GCS POST {uri}' failed with HTTP {upload_response.status_code}" + (f": {detail}" if detail else "")
        )

    def _put_digest_object(self, payload: bytes, sha256: str, *, kind: str, extension: str) -> str:
        """Upload one immutable digest-named object only when it is absent.

        A pre-existing object under the digest name is verified before reuse; a
        corrupted or foreign object is rejected instead of trusted. A concurrent
        submitter landing the same digest between check and upload returns 412
        (``ifGenerationMatch=0`` / ``--no-clobber``), verifies what won, and
        continues without failing.
        """

        uri = f"{self.root_uri}/{kind}/{sha256}{extension}"
        if self._use_http():
            try:
                if self._put_digest_object_http(payload, sha256, kind=kind, uri=uri):
                    return uri
            except httpx.HTTPError:
                pass
        described = self._runner(
            ["gcloud", "storage", "objects", "describe", uri],
            check=False,
            capture_output=True,
        )
        if described.returncode == 0:
            self._verify_stored_digest(uri, sha256, kind=kind)
            return uri
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False) as temporary:
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            try:
                _gcloud_checked(
                    self._runner,
                    ["gcloud", "storage", "cp", "--no-clobber", str(temporary_path), uri],
                )
            except GcsCommandError as error:
                if "HTTPError 412" not in str(error):
                    raise
                # The object appeared between the describe and this upload:
                # a concurrent submitter landed the same digest first. The
                # name is the content's digest, so what they wrote is what
                # we were uploading -- verify it and continue, exactly as if
                # it had been there all along.
                self._verify_stored_digest(uri, sha256, kind=kind)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return uri

    def put(self, artifact: CallableArtifact) -> StoredCallableArtifact:
        """Upload ``artifact`` only when its digest object is absent."""

        _validate_artifact(artifact)
        uri = self._put_digest_object(artifact.payload, artifact.sha256, kind="callables", extension=".pkl")
        return _stored(uri, artifact)

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        """Upload a workspace bundle and return its content-addressed URI."""

        _validate_workspace(payload, sha256)
        return self._put_digest_object(payload, sha256, kind="workspaces", extension=".tar.gz")

    def read(self, uri: str) -> bytes:
        """Read an object over the GCS JSON API, falling back to ``gcloud storage cat``."""

        if not uri.startswith("gs://"):
            raise ValueError("GCSArtifactStore can only read gs:// URIs")
        if self._use_http():
            bucket, object_name = _split_gcs_uri(uri)
            url = f"{_GCS_JSON_API_ROOT}/b/{quote(bucket, safe='')}/o/{quote(object_name, safe='')}"
            try:
                response = self._request_http("GET", url, params={"alt": "media"})
            except httpx.HTTPError:
                response = None
            if response is not None:
                if response.status_code == 200:
                    return response.content
                detail = _gcs_http_error_detail(response)
                raise GcsCommandError(
                    f"'GCS GET {uri}' failed with HTTP {response.status_code}" + (f": {detail}" if detail else "")
                )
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
        """Upload a callable to the control plane's configured storage backend."""

        _validate_artifact(artifact)
        return self.client.upload_managed_callable(artifact, org_id=self.org_id, project_id=self.project_id)

    def put_workspace(self, payload: bytes, sha256: str) -> str:
        """Upload a workspace bundle through the authenticated control-plane API."""

        _validate_workspace(payload, sha256)
        return self.client.upload_managed_workspace(payload, sha256, org_id=self.org_id, project_id=self.project_id)

    def read(self, uri: str) -> bytes:
        """Read a managed result through the authenticated control-plane API."""

        return self.client.read_managed_artifact(uri, org_id=self.org_id, project_id=self.project_id)

    def allocate_result_uri(self, invocation_id: str) -> str:
        """Allocate a logical result URI without exposing the physical backend."""

        _validate_invocation_id(invocation_id)
        return managed_result_uri(invocation_id)


def artifact_store_from_uri(uri: str) -> ArtifactStore:
    """Create the native artifact store selected by ``uri``."""

    if uri.startswith("gs://"):
        return GCSArtifactStore(uri)
    return LocalArtifactStore(uri)
