# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only Python callable runner shim invoked by ``eyvan-native-worker``.

This standalone script imports **zero** Eyvan package modules so a static Rust
``eyvan-native-worker`` daemon can execute ``cloudpickle`` Python callable
workloads using only the workload's own Python interpreter (which only needs
``cloudpickle`` installed) without installing Eyvan or FastAPI on the host.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import gzip
import hashlib
import hmac
import http.client
import inspect
import io
import json
import math
import os
import shutil
import ssl
import sys
import tarfile
import tempfile
import time
import typing as tp
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

FORMAT_VERSION = 1
_RESULT_MAGIC = b"EYVAN-CALLABLE-RESULT\n"
_METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
_HTTP_ATTEMPTS = 3
_RETRYABLE_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_MAX_WORKSPACE_FILES = 20_000
_MAX_WORKSPACE_BYTES = 512 * 1024 * 1024


def _ssl_context(env: tp.Mapping[str, str]) -> ssl.SSLContext | None:
    cafile = env.get("EYVAN_CONTROL_PLANE_CA_FILE") or None
    raw_b64 = env.get("EYVAN_CONTROL_PLANE_CA_B64") or ""
    cadata: str | None = None
    if raw_b64:
        try:
            cadata = base64.b64decode(raw_b64, validate=True).decode("ascii")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            cadata = None
    if cafile is None and cadata is None:
        return None
    ctx = ssl.create_default_context()
    if cafile is not None:
        ctx.load_verify_locations(cafile=cafile)
    if cadata is not None:
        ctx.load_verify_locations(cadata=cadata)
    return ctx


def _retry_delay(error: urllib.error.HTTPError | None, attempt: int) -> float:
    if error is not None and error.headers is not None:
        raw = error.headers.get("Retry-After")
        if raw is not None:
            try:
                delay = float(raw)
                if math.isfinite(delay):
                    return min(max(delay, 0.0), 30.0)
            except ValueError:
                pass
    return min(0.25 * (2**attempt), 2.0)


def _http_request(request: urllib.request.Request, env: tp.Mapping[str, str]) -> bytes:
    ctx = _ssl_context(env)
    opts: dict[str, tp.Any] = {"context": ctx} if ctx is not None else {}
    for attempt in range(_HTTP_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60, **opts) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE_HTTP_STATUS or attempt == _HTTP_ATTEMPTS - 1:
                raise
            delay = _retry_delay(exc, attempt)
            exc.close()
        except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, ConnectionError):
            if attempt == _HTTP_ATTEMPTS - 1:
                raise
            delay = _retry_delay(None, attempt)
        time.sleep(delay)
    raise AssertionError("unreachable")


def _gcp_metadata_token() -> str:
    req = urllib.request.Request(_METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        if resp.headers.get("Metadata-Flavor", "") != "Google":
            raise RuntimeError("metadata token reply did not identify itself as the Google metadata service")
        return str(json.loads(resp.read().decode("utf-8"))["access_token"])


def _parse_gcs(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(uri)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("GCS callable artifacts must use a complete gs://bucket/object URI") from exc
    obj = urllib.parse.unquote(parsed.path.lstrip("/"))
    if (
        parsed.scheme != "gs"
        or not parsed.netloc
        or not obj
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
        or port is not None
    ):
        raise ValueError("GCS callable artifacts must use a complete gs://bucket/object URI")
    return parsed.netloc, obj


def _local_path(uri: str) -> Path:
    if not uri.startswith("file://"):
        return Path(uri).expanduser()
    parsed = urllib.parse.urlsplit(uri)
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError("local callable artifact URIs cannot name a remote host")
    return Path(urllib.parse.unquote(parsed.path))


def _ensure_private_dir(path: Path) -> None:
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700, exist_ok=True)
        if (directory.stat().st_mode & 0o777) != 0o700:
            directory.chmod(0o700)


def _read_uri(uri: str, env: tp.Mapping[str, str], *, token: str | None = None) -> bytes:
    if uri.startswith("gs://"):
        bucket, obj = _parse_gcs(uri)
        url = (
            "https://storage.googleapis.com/storage/v1/b/"
            f"{urllib.parse.quote(bucket, safe='')}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        )
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_gcp_metadata_token()}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()
    if uri.startswith(("http://", "https://")):
        if uri.startswith("http://") and env.get("EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP", "").lower() not in _TRUTHY:
            raise ValueError("HTTP callable artifacts require EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP=1")
        headers = {"X-Eyvan-Artifact-Token": token} if token else {}
        return _http_request(urllib.request.Request(uri, headers=headers), env)
    return _local_path(uri).read_bytes()


def _write_uri(uri: str, payload: bytes, env: tp.Mapping[str, str], *, token: str | None = None) -> None:
    if uri.startswith("gs://"):
        bucket, obj = _parse_gcs(uri)
        url = (
            "https://storage.googleapis.com/upload/storage/v1/b/"
            f"{urllib.parse.quote(bucket, safe='')}/o?uploadType=media&name={urllib.parse.quote(obj, safe='')}"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Authorization": f"Bearer {_gcp_metadata_token()}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()
        return
    if uri.startswith(("http://", "https://")):
        if uri.startswith("http://") and env.get("EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP", "").lower() not in _TRUTHY:
            raise ValueError("HTTP callable results require EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP=1")
        headers = {"Content-Type": "application/octet-stream"}
        if token:
            headers["X-Eyvan-Artifact-Token"] = token
        _http_request(urllib.request.Request(uri, data=payload, headers=headers, method="PUT"), env)
        return
    path = _local_path(uri)
    _ensure_private_dir(path.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _verify_integrity(
    payload: bytes,
    *,
    sha256: str,
    signature: str | None,
    signing_key: bytes | None,
    label: str,
) -> None:
    observed = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(observed, sha256):
        raise ValueError(f"{label} digest mismatch")
    if signing_key is not None:
        expected_sig = hmac.new(signing_key, payload, hashlib.sha256).hexdigest()
        if signature is None or not hmac.compare_digest(expected_sig, signature):
            raise ValueError(f"{label} signature mismatch")


class _BoundedWorkspaceStream:
    """Cap gzip expansion before tarfile can allocate extension metadata."""

    def __init__(self, stream: gzip.GzipFile, limit: int) -> None:
        self.stream = stream
        self.limit = limit
        self.consumed = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.consumed
        requested = remaining + 1 if size < 0 else min(size, remaining + 1)
        data = self.stream.read(requested)
        self.consumed += len(data)
        if self.consumed > self.limit:
            raise ValueError(
                f"workspace archive decompressed stream expands beyond the {self.limit}-byte limit; refusing to continue"
            )
        return data


def _extract_workspace(
    payload: bytes,
    destination: Path,
    *,
    max_total_bytes: int = _MAX_WORKSPACE_BYTES,
    max_files: int = _MAX_WORKSPACE_FILES,
    max_stream_bytes: int | None = None,
) -> None:
    root = destination.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"workspace destination {root} is not empty")
    members = 0
    entries: set[Path] = set()
    total = 0
    stream_limit = (
        max_total_bytes + max_files * tarfile.BLOCKSIZE * 2 + tarfile.RECORDSIZE
        if max_stream_bytes is None
        else max_stream_bytes
    )
    if stream_limit < 0:
        raise ValueError("workspace decompressed stream limit must not be negative")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as gz:
        bounded = _BoundedWorkspaceStream(gz, stream_limit)
        with tarfile.open(fileobj=bounded, mode="r|") as archive:
            for info in archive:
                if info.islnk() or info.issym() or info.ischr() or info.isblk() or info.isfifo() or info.isdev():
                    raise ValueError(f"workspace archive member {info.name!r} is a disallowed file type")
                if not (info.isfile() or info.isdir()):
                    raise ValueError(f"workspace archive member {info.name!r} has an unsupported type")
                members += 1
                if members > max_files:
                    raise ValueError(f"workspace archive contains more than {max_files} entries")
                if (
                    not info.name
                    or info.name.startswith("/")
                    or "\\" in info.name
                    or "\x00" in info.name
                    or ".." in Path(info.name).parts
                ):
                    raise ValueError(f"workspace archive member {info.name!r} escapes workspace")
                target = (root / info.name).resolve()
                if target != root and root not in target.parents:
                    raise ValueError(f"workspace archive member {info.name!r} escapes workspace")
                missing: list[Path] = []
                current = target
                while current != root:
                    if current not in entries:
                        missing.append(current)
                    current = current.parent
                if len(entries) + len(missing) > max_files:
                    raise ValueError(f"workspace archive creates more than {max_files} entries")
                entries.update(missing)
                if info.isdir():
                    target.mkdir(mode=0o755, parents=True, exist_ok=True)
                    continue
                if info.size < 0:
                    raise ValueError(f"workspace archive member {info.name!r} has negative size")
                total += info.size
                if total > max_total_bytes:
                    raise ValueError("workspace archive exceeds uncompressed byte limit")
                extracted = archive.extractfile(info)
                if extracted is None:
                    raise ValueError(f"workspace archive member {info.name!r} has no readable content")
                target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                mode = 0o755 if info.mode & 0o111 else 0o644
                with os.fdopen(os.open(target, flags, mode), "wb") as handle:
                    remaining_member = info.size
                    while True:
                        chunk = extracted.read(64 * 1024)
                        if not chunk:
                            break
                        remaining_member -= len(chunk)
                        if remaining_member < 0:
                            raise ValueError(f"workspace archive member {info.name!r} exceeded declared size")
                        handle.write(chunk)
                target.chmod(mode)
        # Drain padding and trailing gzip data after tar EOF so a trailing gzip bomb cannot slip through.
        while bounded.read(64 * 1024):
            pass


def _owns_result(env: tp.Mapping[str, str]) -> bool:
    def _pair(idx_key: str, cnt_key: str) -> tuple[int, int] | None:
        ri, rc = env.get(idx_key), env.get(cnt_key)
        if ri is None and rc is None:
            return None
        if ri is None or rc is None:
            raise RuntimeError(f"Eyvan callable requires both {idx_key} and {cnt_key}")
        idx, cnt = int(ri), int(rc)
        if cnt < 1 or idx < 0 or idx >= cnt:
            raise RuntimeError("Eyvan callable has invalid replica metadata")
        return idx, cnt

    rep = _pair("EYVAN_REPLICA_INDEX", "EYVAN_REPLICA_COUNT")
    dist = _pair("EYVAN_DISTRIBUTED_PROCESS_ID", "EYVAN_DISTRIBUTED_PROCESS_COUNT")
    if rep is not None and dist is not None and rep != dist:
        raise RuntimeError("Eyvan callable replica and distributed process metadata disagree")
    chosen = dist or rep or (0, 1)
    return chosen[0] == 0


def run_callable_shim(argv: tp.Sequence[str] | None = None, *, environment: tp.Mapping[str, str] | None = None) -> int:
    """Verify, unpack optional workspace, execute a cloudpickle callable, and upload its result."""

    env = os.environ if environment is None else environment
    parser = argparse.ArgumentParser(description="Execute a verified Eyvan callable artifact (stdlib shim)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--uri")
    src.add_argument("--uri-env")
    parser.add_argument("--uri-token-env")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--format-version", type=int, default=FORMAT_VERSION)
    parser.add_argument("--signature")
    res_grp = parser.add_mutually_exclusive_group()
    res_grp.add_argument("--result-uri")
    res_grp.add_argument("--result-uri-env")
    parser.add_argument("--result-token-env")
    ws_grp = parser.add_mutually_exclusive_group()
    ws_grp.add_argument("--workspace-uri")
    ws_grp.add_argument("--workspace-uri-env")
    parser.add_argument("--workspace-token-env")
    parser.add_argument("--workspace-sha256")
    parser.add_argument("--workspace-signature")
    args = parser.parse_args(None if argv is None else list(argv))

    if args.format_version != FORMAT_VERSION:
        raise ValueError(f"unsupported callable format {args.format_version}")
    current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if args.python != current_python:
        raise ValueError(f"callable requires Python {args.python}; current runtime is {current_python}")

    raw_key = env.get("EYVAN_CALLABLE_SIGNING_KEY")
    signing_key = raw_key.encode("utf-8") if raw_key else None
    artifact_uri = args.uri or env.get(args.uri_env or "", "")
    if not artifact_uri:
        raise ValueError("callable artifact URI is empty")
    artifact_token = env.get(args.uri_token_env or "") or None
    result_uri = args.result_uri or env.get(args.result_uri_env or "") or None
    result_token = env.get(args.result_token_env or "") or None

    workspace_uri = args.workspace_uri or env.get(args.workspace_uri_env or "") or None
    if workspace_uri:
        if not args.workspace_sha256:
            raise ValueError("--workspace-sha256 is required when a workspace bundle is attached")
        ws_token = env.get(args.workspace_token_env or "") or None
        ws_bytes = _read_uri(workspace_uri, env, token=ws_token)
        _verify_integrity(
            ws_bytes,
            sha256=args.workspace_sha256,
            signature=args.workspace_signature,
            signing_key=signing_key,
            label="workspace bundle",
        )
        base = Path(env.get("EYVAN_WORKSPACE_DIR") or (Path.cwd() / ".eyvan-workspace"))
        _ensure_private_dir(base)
        dest = Path(tempfile.mkdtemp(dir=base, prefix=f"{args.workspace_sha256[:12]}-"))
        try:
            _extract_workspace(ws_bytes, dest)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        py_paths = [str(dest.resolve())]
        if (dest / "src").is_dir():
            py_paths.append(str((dest / "src").resolve()))
        os.chdir(dest)
        sys.path[:] = [*py_paths, *[p for p in sys.path if p not in py_paths]]
        existing_pp = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = os.pathsep.join([*py_paths, *([existing_pp] if existing_pp else [])])

    payload = _read_uri(artifact_uri, env, token=artifact_token)
    _verify_integrity(
        payload, sha256=args.sha256, signature=args.signature, signing_key=signing_key, label="callable artifact"
    )

    import cloudpickle

    fn = cloudpickle.loads(payload)
    if not callable(fn):
        raise ValueError("callable artifact did not deserialize to a callable")
    call_args = json.loads(env.get("EYVAN_CALL_ARGS_JSON", "[]"))
    call_kwargs = json.loads(env.get("EYVAN_CALL_KWARGS_JSON", "{}"))
    if not isinstance(call_args, list) or not isinstance(call_kwargs, dict):
        raise ValueError("EYVAN_CALL_ARGS_JSON must be a list and EYVAN_CALL_KWARGS_JSON must be an object")

    result = fn(*call_args, **call_kwargs)
    if inspect.isawaitable(result):

        async def _await(awaitable: tp.Awaitable[object]) -> object:
            return await awaitable

        result = asyncio.run(_await(result))

    if result_uri and _owns_result(env):
        res_bytes = cloudpickle.dumps(result)
        header = {
            "format_version": FORMAT_VERSION,
            "python": current_python,
            "sha256": hashlib.sha256(res_bytes).hexdigest(),
            "signature": hmac.new(signing_key, res_bytes, hashlib.sha256).hexdigest() if signing_key else None,
        }
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        _write_uri(result_uri, _RESULT_MAGIC + encoded + b"\n" + res_bytes, env, token=result_token)
    elif result is not None:
        print(json.dumps(result, default=repr))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_callable_shim())
