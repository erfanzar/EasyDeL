# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Dependency-light protocol shared by native and OCI callable workers.

Staged standalone beside the OCI runner without installing ``eyvan``, so it only
imports stdlib, ``cloudpickle``, and its declared staged siblings.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import inspect
import json
import os
import shutil
import sys
import tempfile
import typing as tp
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cloudpickle

try:  # staged OCI layout: siblings on sys.path, no package
    from http_retry import urlopen_retry  # type: ignore[import-not-found]
    from plane_tls import control_plane_urlopen_options  # type: ignore[import-not-found]
except ImportError:
    from eyvan._internal.plane_tls import control_plane_urlopen_options
    from eyvan.worker.runtime.http_retry import urlopen_retry

FORMAT_VERSION = 1
_RESULT_MAGIC = b"EYVAN-CALLABLE-RESULT\n"
_CACHE_MAX_FILES = 128
_WORKSPACE_BASE_ANCHOR: Path | None = None
_ACTIVE_WORKSPACE_PYTHON_PATHS: tuple[str, ...] = ()
JsonValue: tp.TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class CallableArtifact:
    payload: bytes
    sha256: str
    python: str
    format_version: int = FORMAT_VERSION
    signature: str | None = None


@dataclass(frozen=True, slots=True)
class ReplicaContext:
    index: int
    count: int

    @classmethod
    def from_environment(cls, environment: tp.Mapping[str, str]) -> ReplicaContext:
        replica = cls._read_pair(environment, "EYVAN_REPLICA_INDEX", "EYVAN_REPLICA_COUNT")
        distributed = cls._read_pair(environment, "EYVAN_DISTRIBUTED_PROCESS_ID", "EYVAN_DISTRIBUTED_PROCESS_COUNT")
        if replica is not None and distributed is not None and replica != distributed:
            raise RuntimeError("Eyvan callable replica and distributed process metadata disagree")
        return distributed or replica or cls(0, 1)

    @classmethod
    def _read_pair(cls, environment: tp.Mapping[str, str], index_name: str, count_name: str) -> ReplicaContext | None:
        raw_index, raw_count = environment.get(index_name), environment.get(count_name)
        if raw_index is None and raw_count is None:
            return None
        if raw_index is None or raw_count is None:
            raise RuntimeError(f"Eyvan callable requires both {index_name} and {count_name}")
        try:
            index, count = int(raw_index), int(raw_count)
        except ValueError as exc:
            raise RuntimeError("Eyvan callable has invalid replica metadata") from exc
        if count < 1 or index < 0 or index >= count:
            raise RuntimeError("Eyvan callable has invalid replica metadata")
        return cls(index, count)

    @property
    def owns_result(self) -> bool:
        return self.index == 0


class GcsObjectTransfer(tp.Protocol):
    def read_object(self, bucket_name: str, object_name: str) -> bytes: ...
    def write_object(self, bucket_name: str, object_name: str, payload: bytes) -> None: ...


class ArtifactTransfer(tp.Protocol):
    def read(self, uri: str, *, token: str | None = None) -> bytes: ...
    def write(self, uri: str, payload: bytes, *, token: str | None = None) -> None: ...


def _py_mm() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _sign(payload: bytes, signing_key: bytes | None) -> str | None:
    return hmac.new(signing_key, payload, hashlib.sha256).hexdigest() if signing_key else None


def _verify_integrity(
    payload: bytes, *, sha256: str, signature: str | None, signing_key: bytes | None, subject: str
) -> None:
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), sha256):
        raise ValueError(f"{subject} digest mismatch")
    if signing_key is not None:
        expected = hmac.new(signing_key, payload, hashlib.sha256).hexdigest()
        if not isinstance(signature, str) or not hmac.compare_digest(expected, signature):
            raise ValueError(f"{subject} signature mismatch")


def _check_header(
    version: object,
    python: object,
    payload: bytes,
    *,
    sha256: str,
    signature: str | None,
    signing_key: bytes | None,
    label: str,
) -> None:
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported {label} format {version!r}")
    if python != (cur := _py_mm()):
        raise ValueError(f"{label} requires Python {python}; current runtime is {cur}")
    _verify_integrity(payload, sha256=sha256, signature=signature, signing_key=signing_key, subject=f"{label} artifact")


def dump_callable(fn: tp.Callable[..., object], *, signing_key: bytes | None = None) -> CallableArtifact:
    if not callable(fn):
        raise TypeError("callable workloads require a callable object")
    payload = cloudpickle.dumps(fn)
    return CallableArtifact(
        payload, hashlib.sha256(payload).hexdigest(), _py_mm(), signature=_sign(payload, signing_key)
    )


def load_callable(artifact: CallableArtifact, *, signing_key: bytes | None = None) -> tp.Callable[..., object]:
    _check_header(
        artifact.format_version,
        artifact.python,
        artifact.payload,
        sha256=artifact.sha256,
        signature=artifact.signature,
        signing_key=signing_key,
        label="callable",
    )
    if not callable(loaded := cloudpickle.loads(artifact.payload)):
        raise ValueError("callable artifact did not deserialize to a callable")
    return tp.cast(tp.Callable[..., object], loaded)


def dump_result(value: object, *, signing_key: bytes | None = None) -> bytes:
    payload = cloudpickle.dumps(value)
    header = {
        "format_version": FORMAT_VERSION,
        "python": _py_mm(),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "signature": _sign(payload, signing_key),
    }
    return (
        _RESULT_MAGIC
        + json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        + b"\n"
        + payload
    )


def load_result(artifact: bytes, *, signing_key: bytes | None = None) -> object:
    if not artifact.startswith(_RESULT_MAGIC):
        raise ValueError("invalid callable result artifact")
    try:
        encoded_header, payload = artifact[len(_RESULT_MAGIC) :].split(b"\n", 1)
        header = json.loads(encoded_header)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid callable result artifact") from exc
    if not isinstance(header, dict):
        raise ValueError("unsupported callable result format None")
    sig = header.get("signature")
    _check_header(
        header.get("format_version"),
        header.get("python"),
        payload,
        sha256=str(header.get("sha256") or ""),
        signature=sig if isinstance(sig, str) else None,
        signing_key=signing_key,
        label="callable result",
    )
    return cloudpickle.loads(payload)


def _local_path(uri: str) -> Path:
    if not uri.startswith("file://"):
        return Path(uri).expanduser()
    parsed = urlsplit(uri)
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError("local callable artifact URIs cannot name a remote host")
    return Path(unquote(parsed.path))


def _gcs_location(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("GCS callable artifacts must use a complete gs://bucket/object URI") from exc
    obj = unquote(parsed.path.lstrip("/"))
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


def _request_bytes(request: str | urllib.request.Request) -> bytes:
    return urlopen_retry(request, timeout=60, urlopen_options=control_plane_urlopen_options())[1]


def _ensure_private_dir(root: Path, *, chmod_existing: bool = True) -> None:
    missing: list[Path] = []
    cursor = root
    while not cursor.exists():
        missing.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    for d in reversed(missing):
        d.mkdir(mode=0o700, exist_ok=True)
        if chmod_existing and (d.stat().st_mode & 0o777) != 0o700:
            d.chmod(0o700)


class UriArtifactTransfer:
    """Shared local, HTTP, and GCS URI transfer behavior for callable workers."""

    def __init__(self, gcs: GcsObjectTransfer, environment: tp.Mapping[str, str]) -> None:
        self._gcs, self._environment = gcs, environment

    def read(self, uri: str, *, token: str | None = None) -> bytes:
        if uri.startswith("gs://"):
            return self._gcs.read_object(*_gcs_location(uri))
        if uri.startswith(("https://", "http://")):
            self._validate_http(uri, "callable artifacts")
            return _request_bytes(
                urllib.request.Request(uri, headers={"X-Eyvan-Artifact-Token": token}) if token else uri
            )
        return _local_path(uri).read_bytes()

    def write(self, uri: str, payload: bytes, *, token: str | None = None) -> None:
        if uri.startswith("gs://"):
            self._gcs.write_object(*_gcs_location(uri), payload)
            return
        if uri.startswith(("https://", "http://")):
            self._validate_http(uri, "callable results")
            headers = {
                "Content-Type": "application/octet-stream",
                **({"X-Eyvan-Artifact-Token": token} if token else {}),
            }
            _request_bytes(urllib.request.Request(uri, data=payload, headers=headers, method="PUT"))
            return
        path = _local_path(uri)
        _ensure_private_dir(path.parent, chmod_existing=False)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
                temp_path = Path(temp.name)
                temp.write(payload)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp_path, path)
        except BaseException:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

    def _validate_http(self, uri: str, subject: str) -> None:
        if uri.startswith("http://") and self._environment.get("EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP", "").lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            raise ValueError(f"HTTP {subject} require EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP=1")


async def _resolve_awaitable(awaitable: tp.Awaitable[object]) -> object:
    return await awaitable


def _call_arguments(environment: tp.Mapping[str, str]) -> tuple[list[JsonValue], dict[str, JsonValue]]:
    raw_args = tp.cast(JsonValue, json.loads(environment.get("EYVAN_CALL_ARGS_JSON", "[]")))
    raw_kwargs = tp.cast(JsonValue, json.loads(environment.get("EYVAN_CALL_KWARGS_JSON", "{}")))
    if not isinstance(raw_args, list):
        raise ValueError("EYVAN_CALL_ARGS_JSON must decode to a JSON array")
    if not isinstance(raw_kwargs, dict) or any(not isinstance(k, str) for k in raw_kwargs):
        raise ValueError("EYVAN_CALL_KWARGS_JSON must decode to a JSON object with string keys")
    return tp.cast(list[JsonValue], raw_args), tp.cast(dict[str, JsonValue], raw_kwargs)


def _workspace_helpers():
    if __package__:
        from eyvan._internal.workspace import discover_workspace_python_paths, extract_workspace, prepend_pythonpath
    else:  # staged OCI layout: siblings on sys.path, no package
        from workspace import (  # type: ignore[import-not-found,no-redef]
            discover_workspace_python_paths,
            extract_workspace,
            prepend_pythonpath,
        )
    return extract_workspace, discover_workspace_python_paths, prepend_pythonpath


def _workspace_extractor():
    return _workspace_helpers()[0]


def _materialize_workspace(
    payload: bytes, *, sha256: str, signature: str | None, signing_key: bytes | None, environment: tp.Mapping[str, str]
) -> Path:
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), sha256):
        raise ValueError("workspace bundle does not match its content-addressed digest")
    _verify_integrity(payload, sha256=sha256, signature=signature, signing_key=signing_key, subject="workspace bundle")
    global _ACTIVE_WORKSPACE_PYTHON_PATHS, _WORKSPACE_BASE_ANCHOR
    if explicit := environment.get("EYVAN_WORKSPACE_DIR"):
        base = Path(explicit)
    else:
        if _WORKSPACE_BASE_ANCHOR is None or not _WORKSPACE_BASE_ANCHOR.is_dir():
            _WORKSPACE_BASE_ANCHOR = Path.cwd() / ".eyvan-workspace"
        base = _WORKSPACE_BASE_ANCHOR
    _ensure_private_dir(base)
    destination = Path(tempfile.mkdtemp(dir=base, prefix=f"{sha256[:12]}-"))
    _, discover_workspace_python_paths, prepend_pythonpath = _workspace_helpers()
    try:
        _workspace_extractor()(payload, destination)
        (destination / ".eyvan-extraction-complete").write_text(sha256, encoding="utf-8")
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    python_paths = discover_workspace_python_paths(destination)
    ws_entries = [str(p) for p in python_paths]
    os.chdir(destination)
    stale = set(_ACTIVE_WORKSPACE_PYTHON_PATHS)
    sys.path[:] = [*ws_entries, *(e for e in sys.path if e not in ws_entries and e not in stale)]
    existing_pp = os.environ.get("PYTHONPATH")
    if existing_pp and stale:
        cleaned = [e for e in existing_pp.split(os.pathsep) if e and e not in stale]
        existing_pp = os.pathsep.join(cleaned) if cleaned else None
    os.environ["PYTHONPATH"] = prepend_pythonpath(python_paths, existing_pp)
    _ACTIVE_WORKSPACE_PYTHON_PATHS = tuple(ws_entries)
    return destination


def _cache_root(environment: tp.Mapping[str, str]) -> Path | None:
    if not (base := environment.get("EYVAN_NATIVE_WORKER_STATE_DIR")):
        return None
    root = Path(base) / "callable-cache"
    try:
        _ensure_private_dir(root)
        return root
    except OSError:
        return None


def _read_cached(
    transfer: ArtifactTransfer, *, uri: str, token: str | None, expected_sha256: str, cache_root: Path | None
) -> bytes:
    if not expected_sha256 or cache_root is None:
        return transfer.read(uri, token=token)
    candidate = cache_root / f"{expected_sha256}.pkl"
    try:
        return candidate.read_bytes()
    except OSError:
        pass
    payload = transfer.read(uri, token=token)
    if hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected_sha256):
        tmp = candidate.with_name(f"{candidate.name}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, candidate)
            entries = sorted(
                (p for p in cache_root.iterdir() if p.is_file() and p.suffix == ".pkl"), key=lambda p: p.stat().st_mtime
            )
            for old in entries[: max(len(entries) - _CACHE_MAX_FILES, 0)]:
                old.unlink(missing_ok=True)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
    return payload


def _arm_cross_region_guard_if_configured(environment: tp.Mapping[str, str]) -> None:
    policy = (environment.get("EYVAN_CROSS_REGION_POLICY") or "").strip().lower()
    if not policy or policy == "allow":
        return
    import importlib

    last_error: ImportError | None = None
    for module_name in ("eyvan_region_guard", "eyvan.storage._region_guard"):
        try:
            mod = importlib.import_module(module_name)
        except ImportError as exc:
            last_error = exc
            continue
        if callable(is_active := getattr(mod, "is_cross_region_guard_active", None)) and is_active():
            return
        if callable(arm := getattr(mod, "arm_cross_region_guard_from_environment", None)):
            arm(environment)
            return
    detail = f"cross-region runtime guard module is unavailable while policy is {policy!r}" + (
        f": {last_error}" if last_error else ""
    )
    if policy == "ban":
        sys.stderr.write(f"EYVAN_CROSS_REGION_TRANSFER_BANNED: {detail}\n")
        sys.stderr.flush()
        if (environment.get("EYVAN_CROSS_REGION_KILL") or "").strip().lower() in {"1", "true", "yes", "on"}:
            os._exit(95)
        raise RuntimeError(f"cross-region-transfer-banned: {detail}") from last_error
    sys.stderr.write(f"eyvan cross-region guard warning: {detail}\n")
    sys.stderr.flush()


def execute_callable(
    argv: tp.Sequence[str] | None, *, transfer: ArtifactTransfer, environment: tp.Mapping[str, str]
) -> int:
    """Run one signed callable artifact through a concrete URI transfer adapter."""
    parser = argparse.ArgumentParser(description="Execute a trusted Eyvan callable artifact")
    for flags, req in (
        (("--uri", "--uri-env"), True),
        (("--result-uri", "--result-uri-env"), False),
        (("--workspace-uri", "--workspace-uri-env"), False),
    ):
        g = parser.add_mutually_exclusive_group(required=req)
        for flag in flags:
            g.add_argument(flag)
    for flag, kw in (
        ("--uri-token-env", {}),
        ("--sha256", {"required": True}),
        ("--python", {"required": True}),
        ("--format-version", {"type": int, "default": FORMAT_VERSION}),
        ("--signature", {}),
        ("--result-token-env", {}),
        ("--workspace-token-env", {}),
        ("--workspace-sha256", {}),
        ("--workspace-signature", {}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(None if argv is None else list(argv))

    _arm_cross_region_guard_if_configured(environment)
    signing_key = key.encode() if (key := environment.get("EYVAN_CALLABLE_SIGNING_KEY")) else None
    artifact_uri = args.uri or environment.get(args.uri_env or "", "")
    if not artifact_uri:
        raise ValueError("callable artifact URI environment variable is empty")
    cache_root = _cache_root(environment)
    if workspace_uri := (args.workspace_uri or environment.get(args.workspace_uri_env or "") or None):
        if not args.workspace_sha256:
            raise ValueError("--workspace-sha256 is required when a workspace bundle is attached")
        ws_bytes = _read_cached(
            transfer,
            uri=workspace_uri,
            token=environment.get(args.workspace_token_env or "") or None,
            expected_sha256=args.workspace_sha256,
            cache_root=cache_root,
        )
        _materialize_workspace(
            ws_bytes,
            sha256=args.workspace_sha256,
            signature=args.workspace_signature,
            signing_key=signing_key,
            environment=environment,
        )
    art_bytes = _read_cached(
        transfer,
        uri=artifact_uri,
        token=environment.get(args.uri_token_env or "") or None,
        expected_sha256=args.sha256,
        cache_root=cache_root,
    )
    fn = load_callable(
        CallableArtifact(art_bytes, args.sha256, args.python, args.format_version, args.signature),
        signing_key=signing_key,
    )
    call_args, call_kwargs = _call_arguments(environment)
    result = fn(*call_args, **call_kwargs)
    if inspect.isawaitable(result):
        result = asyncio.run(_resolve_awaitable(tp.cast(tp.Awaitable[object], result)))
    if (result_uri := args.result_uri or environment.get(args.result_uri_env or "") or None) and (
        ReplicaContext.from_environment(environment).owns_result
    ):
        transfer.write(
            result_uri,
            dump_result(result, signing_key=signing_key),
            token=environment.get(args.result_token_env or "") or None,
        )
    elif result is not None:
        print(json.dumps(result, default=repr))
    return 0


__all__ = (
    "FORMAT_VERSION",
    "ArtifactTransfer",
    "CallableArtifact",
    "GcsObjectTransfer",
    "ReplicaContext",
    "UriArtifactTransfer",
    "dump_callable",
    "dump_result",
    "execute_callable",
    "load_callable",
    "load_result",
)
