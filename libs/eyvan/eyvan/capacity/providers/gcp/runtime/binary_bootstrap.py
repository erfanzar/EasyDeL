# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Content-addressed staging and VM bootstrap for static Rust ``eyvan-native-worker`` binaries."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import shlex
import stat
import subprocess
import typing as tp
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from eyvan._internal.subprocess_env import provider_cli_env

_BINARY_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BINARY_FILENAME = re.compile(r"^eyvan-native-worker(?:-[A-Za-z0-9._-]+)?$")
_ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_COMMAND_TIMEOUT_S = 60.0
_DEFAULT_MAX_BINARY_BYTES = 256 * 1024 * 1024

#: Supported static Linux target triples for ``eyvan-native-worker`` VM deployments.
SUPPORTED_NATIVE_WORKER_TARGETS: frozenset[str] = frozenset(
    {
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-musl",
    }
)


class NativeWorkerBinaryError(ValueError):
    """Raised when a static native-worker binary artifact or URI fails validation."""


class NativeWorkerBinaryProvider(tp.Protocol):
    """Locate or build one static ``eyvan-native-worker`` binary file."""

    def locate(self) -> Path: ...


class BinaryGcloudRunner(tp.Protocol):
    """Typed subprocess boundary for GCS commands issued during binary staging."""

    def __call__(
        self,
        args: tp.Sequence[str],
        *,
        check: bool,
        capture_output: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]: ...


def _default_gcloud_runner(
    args: tp.Sequence[str],
    *,
    check: bool,
    capture_output: bool,
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, check=check, capture_output=capture_output, timeout=timeout, env=provider_cli_env())


@dataclass(frozen=True, slots=True)
class LocalNativeWorkerBinaryProvider:
    """Provide one pre-built local static ``eyvan-native-worker`` binary with optional SHA-256 pinning."""

    path: Path
    expected_sha256: str | None = None

    def locate(self) -> Path:
        return Path(self.path)


@dataclass(frozen=True, slots=True)
class GcpRuntimeBinaryDestinations:
    """Stable content-addressed GCS destinations for a static native-worker binary."""

    artifact_bucket_uri: str
    fleet_state_uri: str
    native_worker_binary_uri: str
    binary_sha256: str


def validate_native_worker_binary_filename(value: str) -> str:
    """Validate a concrete static ``eyvan-native-worker`` filename without path syntax."""

    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or not value.isascii()
        or "\x00" in value
        or "/" in value
        or "\\" in value
        or _BINARY_FILENAME.fullmatch(value) is None
    ):
        raise NativeWorkerBinaryError(
            "native worker binary filename must start with 'eyvan-native-worker' and contain only safe ASCII characters"
        )
    return value


def validate_binary_sha256(value: str) -> str:
    """Validate a canonical 64-character lowercase SHA-256 hex digest."""

    if not isinstance(value, str) or _BINARY_SHA256.fullmatch(value) is None:
        raise NativeWorkerBinaryError("native worker binary SHA-256 must be 64 lowercase hexadecimal characters")
    return value


def normalize_native_worker_binary_uri(value: str | None, *, artifact_root_uri: str) -> str | None:
    """Validate a staged binary URI under ``<artifact_root>/runtime/binaries/<sha256>/<filename>``."""

    if value is None:
        return None
    if not isinstance(value, str) or value != value.strip() or not value or "\x00" in value:
        raise NativeWorkerBinaryError("native worker binary URI must be a non-empty trimmed gs:// URI")
    parsed = urlsplit(value)
    root_parsed = urlsplit(artifact_root_uri)
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment:
        raise NativeWorkerBinaryError("native worker binary URI must be a concrete gs://bucket/object URI")
    if root_parsed.scheme != "gs" or parsed.netloc != root_parsed.netloc:
        raise NativeWorkerBinaryError(
            "native worker binary must be a content-addressed object below this profile's artifact root"
        )
    root_path = root_parsed.path.strip("/")
    root_segments = tuple(root_path.split("/")) if root_path else ()
    raw_path = parsed.path.strip("/")
    if not raw_path or "//" in parsed.path:
        raise NativeWorkerBinaryError(
            "native worker binary must use artifact-root/runtime/binaries/<sha256>/<binary filename>"
        )
    segments = tuple(raw_path.split("/"))
    if any(not s or s in {".", ".."} or any(c in s for c in ("\\", "*", "?", "[", "]")) for s in segments):
        raise NativeWorkerBinaryError("native worker binary URI must not contain traversal or wildcard characters")
    expected_prefix = (*root_segments, "runtime", "binaries")
    if len(segments) != len(expected_prefix) + 2 or segments[: len(expected_prefix)] != expected_prefix:
        raise NativeWorkerBinaryError(
            "native worker binary must use artifact-root/runtime/binaries/<sha256>/<binary filename>"
        )
    binary_sha256, binary_filename = segments[-2:]
    validate_binary_sha256(binary_sha256)
    validate_native_worker_binary_filename(binary_filename)
    return f"gs://{parsed.netloc}/{'/'.join(segments)}"


def binary_destinations_for(
    *,
    artifact_root_uri: str,
    binary_sha256: str,
    binary_filename: str,
) -> GcpRuntimeBinaryDestinations:
    """Derive immutable content-addressed GCS paths for one static worker binary."""

    digest = validate_binary_sha256(binary_sha256)
    filename = validate_native_worker_binary_filename(binary_filename)
    parsed = urlsplit(artifact_root_uri)
    if parsed.scheme != "gs" or not parsed.netloc:
        raise NativeWorkerBinaryError("artifact_root_uri must be a valid gs:// URI")
    root_uri = artifact_root_uri.rstrip("/")
    return GcpRuntimeBinaryDestinations(
        artifact_bucket_uri=f"gs://{parsed.netloc}",
        fleet_state_uri=f"{root_uri}/control-plane/fleet-state.json",
        native_worker_binary_uri=f"{root_uri}/runtime/binaries/{digest}/{filename}",
        binary_sha256=digest,
    )


def hash_local_binary(
    binary_path: Path,
    *,
    max_binary_bytes: int = _DEFAULT_MAX_BINARY_BYTES,
    expected_sha256: str | None = None,
) -> str:
    """Validate and stream-hash a local regular non-symlink binary file."""

    if not isinstance(binary_path, Path):
        raise NativeWorkerBinaryError("native worker binary provider must return pathlib.Path")
    try:
        metadata = binary_path.lstat()
    except OSError as exc:
        raise NativeWorkerBinaryError(f"native worker binary {binary_path} is not readable: {exc}") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise NativeWorkerBinaryError(f"native worker binary {binary_path} must be a regular file")
    validate_native_worker_binary_filename(binary_path.name)
    if metadata.st_size == 0:
        raise NativeWorkerBinaryError(f"native worker binary {binary_path} must not be empty")
    if metadata.st_size > max_binary_bytes:
        raise NativeWorkerBinaryError(
            f"native worker binary {binary_path} exceeds the {max_binary_bytes}-byte staging limit"
        )
    digest = hashlib.sha256()
    total = 0
    try:
        with binary_path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                total += len(chunk)
                if total > max_binary_bytes:
                    raise NativeWorkerBinaryError(
                        f"native worker binary {binary_path} exceeds the {max_binary_bytes}-byte staging limit"
                    )
                digest.update(chunk)
    except NativeWorkerBinaryError:
        raise
    except OSError as exc:
        raise NativeWorkerBinaryError(f"could not hash native worker binary {binary_path}: {exc}") from exc
    observed = digest.hexdigest()
    if expected_sha256 is not None:
        normalized_expected = validate_binary_sha256(expected_sha256)
        if not hmac.compare_digest(observed, normalized_expected):
            raise NativeWorkerBinaryError(
                f"native worker binary SHA-256 mismatch: expected {normalized_expected}, observed {observed}"
            )
    return observed


def stage_binary_to_gcs(
    *,
    project_id: str,
    artifact_root_uri: str,
    binary_path: Path,
    expected_sha256: str | None = None,
    runner: BinaryGcloudRunner = _default_gcloud_runner,
    command_timeout_s: float = _DEFAULT_COMMAND_TIMEOUT_S,
    max_binary_bytes: int = _DEFAULT_MAX_BINARY_BYTES,
) -> GcpRuntimeBinaryDestinations:
    """Hash, verify, and upload a static binary to GCS with ``--no-clobber`` idempotency."""

    binary_sha256 = hash_local_binary(
        binary_path,
        max_binary_bytes=max_binary_bytes,
        expected_sha256=expected_sha256,
    )
    destinations = binary_destinations_for(
        artifact_root_uri=artifact_root_uri,
        binary_sha256=binary_sha256,
        binary_filename=binary_path.name,
    )
    target_uri = destinations.native_worker_binary_uri
    describe_args = (
        "gcloud",
        "storage",
        "objects",
        "describe",
        target_uri,
        f"--project={project_id}",
        "--format=value(name)",
    )
    existing = _invoke_gcloud(runner, describe_args, command_timeout_s, f"could not inspect staged binary {target_uri}")
    if existing.returncode == 0:
        return destinations
    if not _is_missing(existing):
        raise RuntimeError(_failed_detail(f"could not inspect staged native-worker binary {target_uri}", existing))

    copy_args = (
        "gcloud",
        "storage",
        "cp",
        "--no-clobber",
        str(binary_path),
        target_uri,
        f"--project={project_id}",
    )
    copied = _invoke_gcloud(runner, copy_args, command_timeout_s, f"could not stage binary {target_uri}")
    if copied.returncode == 0:
        return destinations
    if _is_existing_collision(copied):
        confirmed = _invoke_gcloud(
            runner, describe_args, command_timeout_s, f"could not confirm raced binary {target_uri}"
        )
        if confirmed.returncode == 0:
            return destinations
    raise RuntimeError(_failed_detail(f"could not stage native-worker binary at {target_uri}", copied))


def _invoke_gcloud(
    runner: BinaryGcloudRunner,
    args: tuple[str, ...],
    timeout_s: float,
    prefix: str,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return runner(args, check=False, capture_output=True, timeout=timeout_s)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{prefix}: gcloud is not installed or is not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{prefix}: gcloud exceeded {timeout_s:g}s") from exc
    except OSError as exc:
        raise RuntimeError(f"{prefix}: could not start gcloud: {exc}") from exc


def _command_output(result: subprocess.CompletedProcess[bytes]) -> str:
    return b"\n".join((result.stderr or b"", result.stdout or b"")).decode("utf-8", "replace").strip()


def _is_missing(result: subprocess.CompletedProcess[bytes]) -> bool:
    detail = _command_output(result).lower()
    return result.returncode != 0 and ("404" in detail or "not found" in detail or "no urls matched" in detail)


def _is_existing_collision(result: subprocess.CompletedProcess[bytes]) -> bool:
    detail = _command_output(result).lower()
    return result.returncode != 0 and (
        "already exists" in detail or "precondition" in detail or "conditionnotmet" in detail
    )


def _failed_detail(prefix: str, result: subprocess.CompletedProcess[bytes]) -> str:
    output = _command_output(result)
    if output:
        return f"{prefix}: {output[:800]}"
    return f"{prefix} (gcloud exited with status {result.returncode})"


def _callable_shim_bytes() -> bytes:
    shim_path = Path(__file__).resolve().parents[4] / "worker" / "runtime" / "callable_shim.py"
    return shim_path.read_bytes()


def build_static_binary_worker_startup_script(
    *,
    binary_uri: str,
    binary_sha256: str,
    port: int,
    state_dir: str,
    worker_secret_resource: str | None = None,
    worker_secret_file: str | None = None,
    runtime_env: tp.Mapping[str, str] | None = None,
    before_start: str | None = None,
    runtime_setup: str | None = None,
) -> str:
    """Render an idempotent VM startup script for the static Rust ``eyvan-native-worker`` binary.

    Eliminates host Python wheel staging, ``pip install``, and virtualenv drift
    for the host daemon itself. Installs the SHA-256-verified static binary at
    ``/usr/local/bin/eyvan-native-worker`` alongside the stdlib-only
    ``/opt/eyvan-native/callable_shim.py`` runner used only when a job submits
    a ``cloudpickle`` Python callable.
    """

    if not isinstance(binary_uri, str) or not binary_uri.startswith("gs://") or "\x00" in binary_uri:
        raise NativeWorkerBinaryError("binary_uri must be a concrete gs:// URI")
    digest = validate_binary_sha256(binary_sha256)
    if port <= 0 or port > 65535:
        raise NativeWorkerBinaryError("native worker port must be between 1 and 65535")
    if not isinstance(state_dir, str) or not state_dir.strip() or "\x00" in state_dir:
        raise NativeWorkerBinaryError("state_dir must be a non-empty string")
    if (worker_secret_resource is None) == (worker_secret_file is None):
        raise NativeWorkerBinaryError("native worker requires exactly one secret resource or secret file")
    if worker_secret_file is not None:
        secret_path_check = PurePosixPath(worker_secret_file)
        if not secret_path_check.is_absolute() or ".." in secret_path_check.parts or str(secret_path_check) == "/":
            raise NativeWorkerBinaryError("worker_secret_file must be an absolute non-root path without '..'")

    validated_env: dict[str, str] = {}
    if runtime_env is not None:
        for name, value in runtime_env.items():
            if not isinstance(name, str) or _ENVIRONMENT_NAME.fullmatch(name) is None:
                raise NativeWorkerBinaryError(f"invalid runtime environment name {name!r}")
            if not isinstance(value, str) or "\x00" in value:
                raise NativeWorkerBinaryError(f"invalid runtime environment value for {name!r}")
            validated_env[name] = value

    binary_install_path = "/usr/local/bin/eyvan-native-worker"
    staged_binary_path = "/var/lib/eyvan/bootstrap/eyvan-native-worker"
    shim_install_path = "/opt/eyvan-native/callable_shim.py"
    runtime_env_path = "/etc/eyvan-native/workload-runtime.json"
    systemd_runtime_env = "/etc/eyvan-native/systemd-runtime.env"
    runtime_dir = "/run/eyvan-native"
    secret_path = f"{runtime_dir}/worker-secret"
    workload_user = "eyvan-workload"
    workload_group = "eyvan-workload"
    workload_directory = "/var/lib/eyvan/workload"

    shim_b64 = base64.b64encode(_callable_shim_bytes()).decode("ascii")
    sha_record = shlex.quote(f"{digest}  {staged_binary_path}")

    runtime_env_lines: tuple[str, ...] = ()
    if validated_env:
        encoded_env = base64.b64encode(
            json.dumps(validated_env, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        runtime_env_lines = (
            f"(umask 077; printf '%s' {shlex.quote(encoded_env)} | base64 --decode > {shlex.quote(runtime_env_path)})",
            f"chmod 0600 {shlex.quote(runtime_env_path)}",
        )

    exec_parts = [
        binary_install_path,
        "--host 0.0.0.0",
        f"--port {port}",
        f"--state-dir {shlex.quote(state_dir)}",
        f"--secret-file {shlex.quote(secret_path)}",
        f"--callable-shim {shlex.quote(shim_install_path)}",
    ]
    if validated_env:
        exec_parts.append(f"--runtime-env-file {shlex.quote(runtime_env_path)}")
    exec_parts.append("--systemd-transient")

    if worker_secret_file is not None:
        fetch_secret = f"install -o root -g root -m 0600 {shlex.quote(worker_secret_file)} {shlex.quote(secret_path)}"
    else:
        assert worker_secret_resource is not None
        fetch_secret = (
            f"umask 077; gcloud secrets versions access {shlex.quote(worker_secret_resource)} "
            f"> {shlex.quote(secret_path)}"
        )

    unit = "\n".join(
        (
            "[Unit]",
            "Description=Eyvan native worker (static Rust daemon)",
            "After=network-online.target",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            "RuntimeDirectory=eyvan-native",
            "RuntimeDirectoryMode=0700",
            f"Environment=EYVAN_NATIVE_WORKLOAD_USER={workload_user}",
            f"Environment=EYVAN_NATIVE_WORKLOAD_GROUP={workload_group}",
            f"Environment=EYVAN_NATIVE_WORKLOAD_DIRECTORY={workload_directory}",
            f"Environment=XDG_CACHE_HOME={workload_directory}/.cache",
            f"EnvironmentFile={systemd_runtime_env}",
            f"ExecStartPre=/bin/sh -ec {shlex.quote(fetch_secret)}",
            f"ExecStart={' '.join(exec_parts)}",
            "KillMode=control-group",
            "Restart=always",
            "RestartSec=2",
            "",
            "[Install]",
            "WantedBy=multi-user.target",
        )
    )

    lines: list[str] = ["#!/bin/bash", "set -euo pipefail"]
    if before_start and before_start.strip():
        lines.extend(("", before_start.rstrip()))
    lines.extend(
        (
            "",
            "mkdir -p /var/lib/eyvan/bootstrap /opt/eyvan-native /etc/eyvan-native",
            "command -v gcloud >/dev/null 2>&1 || { echo 'Eyvan native worker requires gcloud' >&2; exit 1; }",
            "command -v sha256sum >/dev/null 2>&1 || "
            "{ echo 'Eyvan binary verification requires sha256sum' >&2; exit 1; }",
            "command -v systemd-run >/dev/null 2>&1 && command -v systemctl >/dev/null 2>&1 || "
            "{ echo 'Eyvan requires systemd' >&2; exit 1; }",
            f"gcloud storage cp {shlex.quote(binary_uri)} {shlex.quote(staged_binary_path)}",
            f"printf '%s\\n' {sha_record} | sha256sum --check --strict -",
            f"install -m 0755 {shlex.quote(staged_binary_path)} {shlex.quote(binary_install_path)}",
            f"printf '%s' {shlex.quote(shim_b64)} | base64 --decode > {shlex.quote(shim_install_path)}",
            f"chmod 0644 {shlex.quote(shim_install_path)}",
            "systemd_version=$(systemctl --version | awk 'NR == 1 { print $2 }')",
            "systemd_exit_type_cgroup=0",
            'if [ "${systemd_version}" -ge 250 ] 2>/dev/null; then systemd_exit_type_cgroup=1; fi',
            f"printf 'EYVAN_SYSTEMD_EXIT_TYPE_CGROUP=%s\\n' \"${{systemd_exit_type_cgroup}}\" > {systemd_runtime_env}",
            f"chmod 0644 {systemd_runtime_env}",
            *runtime_env_lines,
            f"getent group {workload_group} >/dev/null 2>&1 || groupadd --system {workload_group}",
            f"id -u {workload_user} >/dev/null 2>&1 || useradd --system --gid {workload_group} "
            f"--home-dir {workload_directory} --create-home --shell /usr/sbin/nologin {workload_user}",
            f"install -d -o {workload_user} -g {workload_group} -m 0750 "
            f"{workload_directory} {workload_directory}/.cache",
            f"install -d -m 0700 {shlex.quote(state_dir)}",
        )
    )
    if runtime_setup and runtime_setup.strip():
        lines.extend(("", runtime_setup.rstrip()))
    lines.extend(
        (
            "cat >/etc/systemd/system/eyvan-native-worker.service <<'EYVAN_NATIVE_WORKER_UNIT'",
            unit,
            "EYVAN_NATIVE_WORKER_UNIT",
            "systemctl daemon-reload",
            "systemctl enable eyvan-native-worker.service",
            "systemctl restart eyvan-native-worker.service",
            "",
        )
    )
    return "\n".join(lines)


__all__ = (
    "SUPPORTED_NATIVE_WORKER_TARGETS",
    "BinaryGcloudRunner",
    "GcpRuntimeBinaryDestinations",
    "LocalNativeWorkerBinaryProvider",
    "NativeWorkerBinaryError",
    "NativeWorkerBinaryProvider",
    "binary_destinations_for",
    "build_static_binary_worker_startup_script",
    "hash_local_binary",
    "normalize_native_worker_binary_uri",
    "stage_binary_to_gcs",
    "validate_binary_sha256",
    "validate_native_worker_binary_filename",
)
