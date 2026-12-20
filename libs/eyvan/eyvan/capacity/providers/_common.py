# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared CLI, HTTP bearer-token, JSON decoding, and option-validation helpers for providers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import threading
import time
import typing as tp
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, is_json_value
from eyvan._internal.subprocess_env import provider_cli_env
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    provider_failure_from_diagnostic,
)

AUTH_FAILURES = frozenset({401, 403})
_SLUG_INVALID = re.compile(r"[^a-z0-9-]+")
_GCS_BUCKET_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{1,61}[a-z0-9])?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SubprocessRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]
BytesSubprocessRunner = Callable[..., subprocess.CompletedProcess[bytes]]
_T = tp.TypeVar("_T")


def run_gcloud_subprocess(
    args: Sequence[str],
    *,
    timeout_s: float | None = None,
    timeout_env: str | None = None,
    default_timeout_s: float = 60.0,
    account: str | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if timeout_s is None:
        raw = os.getenv(timeout_env, str(default_timeout_s)) if timeout_env else str(default_timeout_s)
        timeout_s = max(float(raw), 1.0)
    overrides = dict(env_overrides) if env_overrides else {}
    if account:
        overrides["CLOUDSDK_CORE_ACCOUNT"] = account
    return subprocess.run(
        ["gcloud", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=provider_cli_env(overrides=overrides or None),
    )


def default_bytes_gcloud_runner(
    args: Sequence[str], *, check: bool, capture_output: bool, timeout: float
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, check=check, capture_output=capture_output, timeout=timeout, env=provider_cli_env())


def gcloud_failed_detail(result: subprocess.CompletedProcess[str], fallback: str) -> str:
    return (result.stderr or result.stdout).strip() or fallback


def decode_json_object(text: str, *, error_cls: type[Exception], label: str = "gcloud") -> JsonObject:
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise error_cls(f"{label} returned invalid JSON: {exc}") from exc
    if not is_json_object(decoded):
        raise error_cls(f"{label} returned a non-object JSON payload")
    return decoded


def gcloud_describe_json(
    run_fn: SubprocessRunner,
    args: Sequence[str],
    *,
    resource: str,
    error_cls: type[Exception],
    fallback: str,
    decoder: Callable[[str], JsonObject] | None = None,
) -> JsonObject | None:
    result = run_fn(args)
    if gcloud_not_found(result):
        return None
    if result.returncode != 0:
        raise error_cls(gcloud_failed_detail(result, fallback))
    return (
        decoder(result.stdout)
        if decoder is not None
        else decode_json_object(result.stdout, error_cls=error_cls, label=resource)
    )


def gcloud_list_json(
    run_fn: SubprocessRunner,
    args: Sequence[str],
    *,
    error_cls: type[Exception],
    label: str,
    failed_prefix: str | None = None,
) -> list[tp.Any]:
    res = run_fn(args)
    if res.returncode != 0:
        detail = gcloud_failed_detail(res, f"gcloud returned exit status {res.returncode}")
        raise error_cls(f"{failed_prefix}: {detail}" if failed_prefix else detail)
    try:
        decoded = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise error_cls(f"{label} returned invalid JSON: {exc.msg}") from exc
    if not isinstance(decoded, list):
        raise error_cls(f"{label} did not return a JSON array")
    return decoded


class GcloudProviderBase:
    """Shared gcloud subprocess runner, JSON decode, and idempotent CRUD lifecycle."""

    _error_cls: tp.ClassVar[type[CapacityProviderError]] = CapacityProviderError
    _default_runner: tp.ClassVar[SubprocessRunner]
    _transient_delete_errors: tp.ClassVar[tuple[type[BaseException], ...]] = (CapacityProviderError,)
    _recover_on_error: tp.ClassVar[bool] = False
    delete_wait_timeout_s: float = 600.0

    def __init__(self, *, runner: SubprocessRunner | None = None, delete_wait_timeout_s: float = 600.0):
        self._runner = runner or type(self)._default_runner
        self.delete_wait_timeout_s = delete_wait_timeout_s

    def _run(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return run_gcloud_checked(self._runner, args, error_cls=self._error_cls)

    def _describe_json(
        self,
        args: Sequence[str],
        resource: str,
        fallback: str,
        decoder: Callable[[str], JsonObject] | None = None,
    ) -> JsonObject | None:
        return gcloud_describe_json(
            self._run, args, resource=resource, error_cls=self._error_cls, fallback=fallback, decoder=decoder
        )

    def _idempotent_create(
        self,
        describe_validated: Callable[[], _T | None],
        run_create: Callable[[], subprocess.CompletedProcess[str]],
        label: str,
        fallback: str,
        on_failure: Callable[[str], None] | None = None,
    ) -> _T:
        if (existing := describe_validated()) is not None:
            return existing
        err_cls = self._error_cls
        try:
            res = run_create()
        except err_cls:
            if self._recover_on_error and (existing := describe_validated()) is not None:
                return existing
            raise
        if res.returncode != 0:
            if (existing := describe_validated()) is not None:
                return existing
            diag = gcloud_failed_detail(res, fallback)
            if on_failure is not None:
                on_failure(diag)
            code = provider_failure_from_diagnostic(diag)
            raise err_cls(diag) if code is None else err_cls(diag, code=code)
        if (created := describe_validated()) is None:
            raise err_cls(f"{label} was not visible after creation")
        return created

    def _idempotent_delete(
        self,
        describe: Callable[[], _T | None],
        verify_owner: Callable[[_T], None],
        delete_args: Sequence[str],
        label: str,
        fallback: str,
    ) -> None:
        if (existing := describe()) is None:
            return
        verify_owner(existing)
        err_cls = self._error_cls
        try:
            res = self._run(delete_args)
        except err_cls:
            if self._recover_on_error and describe() is None:
                return
            raise
        if res.returncode != 0:
            if describe() is not None:
                raise err_cls(gcloud_failed_detail(res, fallback))
            return
        wait_for_deletion(
            lambda: describe() is not None,
            timeout_s=self.delete_wait_timeout_s,
            label=label,
            error_cls=err_cls,
            transient_errors=self._transient_delete_errors,
        )


def validate_quota_bounds(
    quota_tpus: int | None, available_tpus: int | None, usage_observed_at: datetime | None
) -> None:
    for name, val in (("quota_tpus", quota_tpus), ("available_tpus", available_tpus)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
            raise ValueError(f"{name} must be a non-negative integer or None")
    if quota_tpus is None:
        if available_tpus is not None or usage_observed_at is not None:
            raise ValueError("unlimited quota must not carry a finite usage observation")
    elif available_tpus is None:
        if usage_observed_at is not None:
            raise ValueError("usage_observed_at requires available_tpus")
    else:
        if available_tpus > quota_tpus:
            raise ValueError("available_tpus must not exceed quota_tpus")
        if usage_observed_at is not None and (
            not isinstance(usage_observed_at, datetime) or usage_observed_at.tzinfo is None
        ):
            raise ValueError("usage_observed_at must be timezone-aware when set")


def append_gcloud_flags(args: list[str], pairs: Sequence[tuple[str, str | None]]) -> None:
    for flag, val in pairs:
        if val:
            args.extend((flag, val))


def run_cli_json(
    runner: SubprocessRunner,
    command: Sequence[str],
    *,
    error_cls: type[Exception],
    default_empty: str = "[]",
    label: str | None = None,
) -> JsonValue:
    desc = label or f"gcloud {' '.join(command[:4])}"
    try:
        result = runner(command)
    except (OSError, subprocess.SubprocessError) as exc:
        raise error_cls(f"{desc} failed: {exc}") from exc
    if result.returncode != 0:
        raise error_cls(f"{desc} failed: {gcloud_failed_detail(result, str(result.returncode))}")
    try:
        value = json.loads(result.stdout or default_empty)
    except json.JSONDecodeError as exc:
        raise error_cls(f"{desc} returned invalid JSON") from exc
    if not is_json_value(value):
        raise error_cls(f"{desc} returned unsupported JSON values")
    return value


class BearerTokenMixin:
    """Thread-safe bearer-token cache with collapsed refresh on HTTP 401/403."""

    token_source: Callable[[], str]
    _token: str | None
    _token_lock: threading.Lock

    def _current_token(self) -> str:
        self._token = self._token or self.token_source()
        return self._token

    def _refresh_token(self, stale: str | None) -> str:
        with self._token_lock:
            if self._token is None or self._token == stale:
                self._token = self.token_source()
            return self._token

    def _get_with_auth_retry(
        self, client: httpx.Client, url: str, *, params: Mapping[str, tp.Any] | None = None, token: str
    ) -> tuple[httpx.Response, str]:
        response = client.get(url, params=params, headers={"Authorization": f"Bearer {token}"})
        if response.status_code in AUTH_FAILURES:
            token = self._refresh_token(token)
            response = client.get(url, params=params, headers={"Authorization": f"Bearer {token}"})
        return response, token


def validate_trimmed_str(value: JsonValue, name: str, *, prefix: str, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{prefix} option {name!r} must be a non-empty trimmed string")
    return value


def validate_script_str(value: JsonValue, name: str, *, prefix: str, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{prefix} option {name!r} must be a non-empty NUL-free script")
    return value


def validate_str_list(value: JsonValue, name: str, *, prefix: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{prefix} option {name!r} must be a list of strings")
    return [tp.cast(str, validate_trimmed_str(item, name, prefix=prefix)) for item in value]


def validate_str_map(value: JsonValue, name: str, *, prefix: str) -> dict[str, str]:
    if value is None:
        return {}
    if not is_json_object(value):
        raise ValueError(f"{prefix} option {name!r} must be a string mapping")
    result: dict[str, str] = {}
    for k, v in value.items():
        if not k.strip() or k != k.strip():
            raise ValueError(f"{prefix} option {name!r} keys must be non-empty trimmed strings")
        result[k] = tp.cast(str, validate_trimmed_str(v, f"{name}[{k}]", prefix=prefix))
    return result


def extract_provider_options(
    desired: Mapping[str, JsonValue],
    *,
    allowed_keys: Iterable[str],
    label: str,
    merge_top_level: bool = False,
    unknown_style: str = "unsupported",
) -> JsonObject:
    nested_values = [desired[n] for n in ("provider_config", "provider_options") if desired.get(n) is not None]
    if len(nested_values) > 1:
        raise ValueError("set only one of provider_config or provider_options")
    nested = nested_values[0] if nested_values else {}
    if not is_json_object(nested):
        raise ValueError(f"{label} provider options must be a mapping")
    allowed = frozenset(allowed_keys)
    if unknown := sorted(str(k) for k in nested if k not in allowed):
        supported = ", ".join(sorted(allowed))
        if unknown_style == "unknown":
            raise ValueError(f"unknown {label} provider option: {unknown[0]}; accepted keys are {supported}")
        raise ValueError(f"unsupported {label} provider option(s): {', '.join(unknown)} (supported: {supported})")
    return {**nested, **{k: desired[k] for k in allowed if k in desired}} if merge_top_level else nested


def gcloud_not_found(result: subprocess.CompletedProcess[str]) -> bool:
    detail = f"{result.stdout}\n{result.stderr}".lower()
    return result.returncode != 0 and ("not_found" in detail or "not found" in detail or "404" in detail)


def run_gcloud_checked(
    runner: SubprocessRunner, args: Sequence[str], *, error_cls: type[CapacityProviderError]
) -> subprocess.CompletedProcess[str]:
    try:
        return runner(args)
    except subprocess.TimeoutExpired as exc:
        raise error_cls(str(exc), code=CapacityProviderFailureCode.PROVIDER_ERROR) from exc


def gcloud_mapping_flag(values: Mapping[str, str], *, label: str) -> str:
    items = [f"{k}={v}" for k, v in sorted(values.items())]
    if all("," not in i for i in items):
        return ",".join(items)
    for d in ("|", ";", "~", ":"):
        if all(d not in i for i in items):
            return f"^{d}^{d.join(items)}"
    raise ValueError(f"{label} metadata contains unsupported delimiter characters")


def run_with_startup_script(
    run_fn: Callable[[Sequence[str]], subprocess.CompletedProcess[str]],
    build_args: Callable[[str | None], Sequence[str]],
    startup_script: str | None,
    *,
    before_run: Callable[[], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    def run(path: str | None) -> subprocess.CompletedProcess[str]:
        args = build_args(path)
        if before_run is not None:
            before_run()
        return run_fn(args)

    if not startup_script:
        return run(None)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as script:
        script.write(startup_script)
        script.flush()
        return run(script.name)


def wait_for_deletion(
    exists_fn: Callable[[], bool],
    *,
    timeout_s: float,
    label: str,
    error_cls: type[CapacityProviderError],
    transient_errors: tuple[type[BaseException], ...],
) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if not exists_fn():
                return
        except transient_errors:
            pass
        if (remaining := deadline - time.monotonic()) <= 0:
            raise error_cls(
                f"{label} still exists after delete (waited {timeout_s:g} seconds for its removal)",
                code=CapacityProviderFailureCode.PROVIDER_ERROR,
            )
        time.sleep(min(2, remaining))


def parse_native_worker_port(metadata: Mapping[str, JsonValue], *, cell_name: str, error_cls: type[Exception]) -> int:
    raw = metadata.get("native_worker_port", 8100)
    if isinstance(raw, bool):
        raise error_cls(f"cell {cell_name!r} has an invalid native worker port")
    try:
        port = int(tp.cast(int | str | float, raw))
    except (TypeError, ValueError) as exc:
        raise error_cls(f"cell {cell_name!r} has an invalid native worker port") from exc
    if not 1 <= port <= 65535:
        raise error_cls(f"cell {cell_name!r} has an invalid native worker port")
    return port


def parse_gcs_uri(
    value: str, *, field_name: str, error_cls: type[Exception], strict_bucket_dots: bool = True
) -> tuple[str, str | None]:
    if not isinstance(value, str) or value != value.strip() or not value or "\x00" in value:
        raise error_cls(f"{field_name} must be a non-empty gs://bucket[/prefix] URI")
    parsed = urlsplit(value)
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment:
        raise error_cls(f"{field_name} must be a gs://bucket[/prefix] URI without query or fragment")
    bucket = parsed.netloc
    if not _GCS_BUCKET_RE.fullmatch(bucket) or (
        strict_bucket_dots and (".." in bucket or ".-" in bucket or "-." in bucket)
    ):
        raise error_cls(f"{field_name} has an invalid GCS bucket name")
    if not (raw_path := parsed.path.rstrip("/")):
        return bucket, None
    if not raw_path.startswith("/"):
        raise error_cls(f"{field_name} must use a valid GCS object prefix")
    segments = raw_path[1:].split("/")
    if any(not s or s in {".", ".."} or any(c in s for c in ("\\", "*", "?", "[", "]")) for s in segments):
        raise error_cls(f"{field_name} must use a concrete GCS object prefix without wildcards")
    return bucket, "/".join(segments)


def normalize_content_addressed_gcs_uri(
    value: str | None,
    *,
    artifact_root_uri: str,
    subdir: str,
    label: str,
    layout_hint: str,
    error_cls: type[Exception],
    validate_sha256: Callable[[str], tp.Any],
    validate_filename: Callable[[str], tp.Any],
    strict_bucket_dots: bool = True,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value != value.strip() or not value or "\x00" in value:
        raise error_cls(f"{label} must be a non-empty trimmed gs:// URI")
    parsed = urlsplit(value)
    root_parsed = urlsplit(artifact_root_uri)
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment:
        raise error_cls(f"{label} must be a concrete gs://bucket/object URI")
    if root_parsed.scheme != "gs" or parsed.netloc != root_parsed.netloc:
        raise error_cls(f"{label} must be a content-addressed object below this profile's artifact root")
    if "//" in parsed.path:
        raise error_cls(f"{label} must use {layout_hint}")
    bucket, path = parse_gcs_uri(value, field_name=label, error_cls=error_cls, strict_bucket_dots=strict_bucket_dots)
    if path is None:
        raise error_cls(f"{label} must use {layout_hint}")
    root_path = root_parsed.path.strip("/")
    expected_prefix = (*(tuple(root_path.split("/")) if root_path else ()), "runtime", subdir)
    segments = tuple(path.split("/"))
    if len(segments) != len(expected_prefix) + 2 or segments[: len(expected_prefix)] != expected_prefix:
        raise error_cls(f"{label} must use {layout_hint}")
    validate_sha256(segments[-2])
    validate_filename(segments[-1])
    return f"gs://{bucket}/{'/'.join(segments)}"


def bytes_command_output(result: subprocess.CompletedProcess[bytes]) -> str:
    return b"\n".join((result.stderr or b"", result.stdout or b"")).decode("utf-8", "replace").strip()


def is_gcs_missing(result: subprocess.CompletedProcess[bytes]) -> bool:
    detail = bytes_command_output(result).lower()
    return result.returncode != 0 and ("404" in detail or "not found" in detail or "no urls matched" in detail)


def is_gcs_collision(result: subprocess.CompletedProcess[bytes]) -> bool:
    detail = bytes_command_output(result).lower()
    return result.returncode != 0 and (
        "already exists" in detail or "precondition" in detail or "conditionnotmet" in detail
    )


def failed_bytes_command_detail(prefix: str, result: subprocess.CompletedProcess[bytes]) -> str:
    output = bytes_command_output(result)
    return f"{prefix}: {output[:800]}" if output else f"{prefix} (gcloud exited with status {result.returncode})"


def invoke_bytes_runner(
    runner: BytesSubprocessRunner,
    args: Sequence[str],
    *,
    timeout_s: float,
    prefix: str,
    make_error: Callable[[str], Exception],
) -> subprocess.CompletedProcess[bytes]:
    try:
        return runner(args, check=False, capture_output=True, timeout=timeout_s)
    except FileNotFoundError as exc:
        raise make_error(f"{prefix}: gcloud is not installed or is not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise make_error(f"{prefix}: gcloud exceeded {timeout_s:g}s") from exc
    except OSError as exc:
        raise make_error(f"{prefix}: could not start gcloud: {exc}") from exc


def hash_regular_file(
    path: Path,
    *,
    max_bytes: int,
    label: str,
    validate_name: Callable[[str], str],
    make_error: Callable[[str], Exception],
    reject_empty: bool = False,
) -> str:
    if not isinstance(path, Path):
        raise make_error(f"{label} provider must return pathlib.Path")
    try:
        meta = path.lstat()
    except OSError as exc:
        raise make_error(f"{label} {path} is not readable: {exc}") from exc
    if stat.S_ISLNK(meta.st_mode) or not stat.S_ISREG(meta.st_mode):
        raise make_error(f"{label} {path} must be a regular file")
    validate_name(path.name)
    if reject_empty and meta.st_size == 0:
        raise make_error(f"{label} {path} must not be empty")
    if meta.st_size > max_bytes:
        raise make_error(f"{label} {path} exceeds the {max_bytes}-byte staging limit")
    digest = hashlib.sha256()
    total = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                if (total := total + len(chunk)) > max_bytes:
                    raise make_error(f"{label} {path} exceeds the {max_bytes}-byte staging limit")
                digest.update(chunk)
    except OSError as exc:
        raise make_error(f"could not hash {label} {path}: {exc}") from exc
    return digest.hexdigest()


def stage_gcs_object_noclobber(
    *,
    runner: BytesSubprocessRunner,
    project_id: str,
    local_path: Path,
    target_uri: str,
    label: str,
    timeout_s: float,
    make_error: Callable[[str], Exception],
) -> None:
    desc_args = (
        "gcloud",
        "storage",
        "objects",
        "describe",
        target_uri,
        f"--project={project_id}",
        "--format=value(name)",
    )
    existing = invoke_bytes_runner(
        runner,
        desc_args,
        timeout_s=timeout_s,
        prefix=f"could not inspect staged {label} {target_uri}",
        make_error=make_error,
    )
    if existing.returncode == 0:
        return
    if not is_gcs_missing(existing):
        raise make_error(failed_bytes_command_detail(f"could not inspect staged {label} {target_uri}", existing))
    copied = invoke_bytes_runner(
        runner,
        ("gcloud", "storage", "cp", "--no-clobber", str(local_path), target_uri, f"--project={project_id}"),
        timeout_s=timeout_s,
        prefix=f"could not stage {label} at {target_uri}",
        make_error=make_error,
    )
    if copied.returncode == 0:
        return
    if is_gcs_collision(copied) and (
        invoke_bytes_runner(
            runner,
            desc_args,
            timeout_s=timeout_s,
            prefix=f"could not confirm raced {label} at {target_uri}",
            make_error=make_error,
        ).returncode
        == 0
    ):
        return
    raise make_error(failed_bytes_command_detail(f"could not stage {label} at {target_uri}", copied))


def sanitized_gcp_name(
    raw: str,
    *,
    prefix: str = "",
    suffix: str = "",
    max_len: int = 63,
    default: str = "cell",
    require_alpha: bool = False,
) -> str:
    norm = _SLUG_INVALID.sub("-", raw.strip().lower()).strip("-") or default
    if require_alpha and not norm[0].isalpha():
        norm = f"{default}-{norm}"
    budget = max_len - len(prefix) - len(suffix)
    return f"{prefix}{norm[:budget].rstrip('-')}{suffix}"


def short_sha256(value: str, length: int = 8) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def classify_http_error(
    provider: str,
    *,
    code: str,
    message: str,
    capacity_codes: frozenset[str],
    conclusive_codes: frozenset[str],
    throttling_codes: frozenset[str] = frozenset(),
    status_code: int | None = None,
    throttle_label: str = "rate limiting this account",
) -> CapacityProviderError:
    if code in capacity_codes:
        return CapacityProviderError(
            f"{provider} has no capacity for this request ({code}): {message}", code=CapacityProviderFailureCode.STOCKOUT
        )
    if code in throttling_codes or status_code == 429:
        tag = f" ({code})" if code else ""
        return CapacityProviderError(
            f"{provider} is {throttle_label}{tag}: {message}", code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
        )
    if code in conclusive_codes or (status_code is not None and 400 <= status_code < 500):
        return CapacityProviderError(
            f"{provider} refused this request ({code or status_code}): {message}",
            code=CapacityProviderFailureCode.CONFIGURATION,
        )
    tag = code or (str(status_code) if status_code is not None else "unclassified")
    return CapacityProviderError(
        f"{provider} call did not conclude ({tag}): {message}", code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
    )


__all__ = (
    "AUTH_FAILURES",
    "BearerTokenMixin",
    "BytesSubprocessRunner",
    "GcloudProviderBase",
    "SubprocessRunner",
    "append_gcloud_flags",
    "bytes_command_output",
    "classify_http_error",
    "decode_json_object",
    "default_bytes_gcloud_runner",
    "extract_provider_options",
    "failed_bytes_command_detail",
    "gcloud_describe_json",
    "gcloud_failed_detail",
    "gcloud_list_json",
    "gcloud_mapping_flag",
    "gcloud_not_found",
    "hash_regular_file",
    "invoke_bytes_runner",
    "is_gcs_collision",
    "is_gcs_missing",
    "normalize_content_addressed_gcs_uri",
    "parse_gcs_uri",
    "parse_native_worker_port",
    "run_cli_json",
    "run_gcloud_checked",
    "run_gcloud_subprocess",
    "run_with_startup_script",
    "sanitized_gcp_name",
    "short_sha256",
    "stage_gcs_object_noclobber",
    "validate_quota_bounds",
    "validate_script_str",
    "validate_str_list",
    "validate_str_map",
    "validate_trimmed_str",
    "wait_for_deletion",
)
