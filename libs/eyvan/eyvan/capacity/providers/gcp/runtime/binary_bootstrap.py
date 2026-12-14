# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Content-addressed staging and VM bootstrap for static Rust ``eyvan-native-worker`` binaries."""

from __future__ import annotations

import base64
import hmac
import json
import re
import shlex
import subprocess
import typing as tp
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from eyvan.capacity.providers._common import (
    default_bytes_gcloud_runner,
    hash_regular_file,
    normalize_content_addressed_gcs_uri,
    stage_gcs_object_noclobber,
)

_BINARY_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BINARY_FILENAME = re.compile(r"^eyvan-native-worker(?:-[A-Za-z0-9._-]+)?$")
_ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_COMMAND_TIMEOUT_S = 60.0
_DEFAULT_MAX_BINARY_BYTES = 256 * 1024 * 1024
_default_gcloud_runner = default_bytes_gcloud_runner

SUPPORTED_NATIVE_WORKER_TARGETS: frozenset[str] = frozenset({"x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"})


class NativeWorkerBinaryError(ValueError):
    """Raised when a static native-worker binary artifact or URI fails validation."""


class NativeWorkerBinaryProvider(tp.Protocol):
    def locate(self) -> Path: ...


class BinaryGcloudRunner(tp.Protocol):
    def __call__(
        self, args: tp.Sequence[str], *, check: bool, capture_output: bool, timeout: float
    ) -> subprocess.CompletedProcess[bytes]: ...


@dataclass(frozen=True, slots=True)
class LocalNativeWorkerBinaryProvider:
    path: Path
    expected_sha256: str | None = None

    def locate(self) -> Path:
        return Path(self.path)


@dataclass(frozen=True, slots=True)
class GcpRuntimeBinaryDestinations:
    artifact_bucket_uri: str
    fleet_state_uri: str
    native_worker_binary_uri: str
    binary_sha256: str


def validate_native_worker_binary_filename(value: str) -> str:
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
    if not isinstance(value, str) or _BINARY_SHA256.fullmatch(value) is None:
        raise NativeWorkerBinaryError("native worker binary SHA-256 must be 64 lowercase hexadecimal characters")
    return value


def normalize_native_worker_binary_uri(value: str | None, *, artifact_root_uri: str) -> str | None:
    return normalize_content_addressed_gcs_uri(
        value,
        artifact_root_uri=artifact_root_uri,
        subdir="binaries",
        label="native worker binary",
        layout_hint="artifact-root/runtime/binaries/<sha256>/<binary filename>",
        error_cls=NativeWorkerBinaryError,
        validate_sha256=validate_binary_sha256,
        validate_filename=validate_native_worker_binary_filename,
        strict_bucket_dots=False,
    )


def binary_destinations_for(
    *, artifact_root_uri: str, binary_sha256: str, binary_filename: str
) -> GcpRuntimeBinaryDestinations:
    digest = validate_binary_sha256(binary_sha256)
    filename = validate_native_worker_binary_filename(binary_filename)
    parsed = urlsplit(artifact_root_uri)
    if parsed.scheme != "gs" or not parsed.netloc:
        raise NativeWorkerBinaryError("artifact_root_uri must be a valid gs:// URI")
    root = artifact_root_uri.rstrip("/")
    return GcpRuntimeBinaryDestinations(
        f"gs://{parsed.netloc}",
        f"{root}/control-plane/fleet-state.json",
        f"{root}/runtime/binaries/{digest}/{filename}",
        digest,
    )


def hash_local_binary(
    binary_path: Path, *, max_binary_bytes: int = _DEFAULT_MAX_BINARY_BYTES, expected_sha256: str | None = None
) -> str:
    observed = hash_regular_file(
        binary_path,
        max_bytes=max_binary_bytes,
        label="native worker binary",
        validate_name=validate_native_worker_binary_filename,
        make_error=NativeWorkerBinaryError,
        reject_empty=True,
    )
    if expected_sha256 is not None:
        exp = validate_binary_sha256(expected_sha256)
        if not hmac.compare_digest(observed, exp):
            raise NativeWorkerBinaryError(f"native worker binary SHA-256 mismatch: expected {exp}, observed {observed}")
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
    sha = hash_local_binary(binary_path, max_binary_bytes=max_binary_bytes, expected_sha256=expected_sha256)
    dest = binary_destinations_for(
        artifact_root_uri=artifact_root_uri, binary_sha256=sha, binary_filename=binary_path.name
    )
    stage_gcs_object_noclobber(
        runner=runner,
        project_id=project_id,
        local_path=binary_path,
        target_uri=dest.native_worker_binary_uri,
        label="native-worker binary",
        timeout_s=command_timeout_s,
        make_error=RuntimeError,
    )
    return dest


def _callable_shim_bytes() -> bytes:
    return (Path(__file__).resolve().parents[4] / "worker" / "runtime" / "callable_shim.py").read_bytes()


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
    if not isinstance(binary_uri, str) or not binary_uri.startswith("gs://") or "\x00" in binary_uri:
        raise NativeWorkerBinaryError("binary_uri must be a concrete gs:// URI")
    digest = validate_binary_sha256(binary_sha256)
    if not 1 <= port <= 65535:
        raise NativeWorkerBinaryError("native worker port must be between 1 and 65535")
    if not isinstance(state_dir, str) or not state_dir.strip() or "\x00" in state_dir:
        raise NativeWorkerBinaryError("state_dir must be a non-empty string")
    if (worker_secret_resource is None) == (worker_secret_file is None):
        raise NativeWorkerBinaryError("native worker requires exactly one secret resource or secret file")
    if worker_secret_file is not None:
        sc = PurePosixPath(worker_secret_file)
        if not sc.is_absolute() or ".." in sc.parts or str(sc) == "/":
            raise NativeWorkerBinaryError("worker_secret_file must be an absolute non-root path without '..'")
    validated_env: dict[str, str] = {}
    for k, v in (runtime_env or {}).items():
        if not isinstance(k, str) or _ENVIRONMENT_NAME.fullmatch(k) is None:
            raise NativeWorkerBinaryError(f"invalid runtime environment name {k!r}")
        if not isinstance(v, str) or "\x00" in v:
            raise NativeWorkerBinaryError(f"invalid runtime environment value for {k!r}")
        validated_env[k] = v

    bin_path = "/usr/local/bin/eyvan-native-worker"
    staged = "/var/lib/eyvan/bootstrap/eyvan-native-worker"
    shim_path = "/opt/eyvan-native/callable_shim.py"
    env_path = "/etc/eyvan-native/workload-runtime.json"
    sys_env = "/etc/eyvan-native/systemd-runtime.env"
    sec_path = "/run/eyvan-native/worker-secret"
    wuser = "eyvan-workload"
    wdir = "/var/lib/eyvan/workload"
    shim_b64 = base64.b64encode(_callable_shim_bytes()).decode("ascii")
    env_lines: tuple[str, ...] = ()
    if validated_env:
        enc = base64.b64encode(json.dumps(validated_env, sort_keys=True, separators=(",", ":")).encode("utf-8")).decode(
            "ascii"
        )
        env_lines = (
            f"(umask 077; printf '%s' {shlex.quote(enc)} | base64 --decode > {shlex.quote(env_path)})",
            f"chmod 0600 {shlex.quote(env_path)}",
        )
    exec_cmd = " ".join(
        (
            bin_path,
            "--host 0.0.0.0",
            f"--port {port}",
            f"--state-dir {shlex.quote(state_dir)}",
            f"--secret-file {shlex.quote(sec_path)}",
            f"--callable-shim {shlex.quote(shim_path)}",
            *([f"--runtime-env-file {shlex.quote(env_path)}"] if validated_env else []),
            "--systemd-transient",
        )
    )
    fetch_sec = (
        f"install -o root -g root -m 0600 {shlex.quote(worker_secret_file)} {shlex.quote(sec_path)}"
        if worker_secret_file is not None
        else (
            f"umask 077; gcloud secrets versions access {shlex.quote(str(worker_secret_resource))} "
            f"> {shlex.quote(sec_path)}"
        )
    )
    unit = (
        "[Unit]\nDescription=Eyvan native worker (static Rust daemon)\n"
        "After=network-online.target\nWants=network-online.target\n\n"
        "[Service]\nType=simple\nRuntimeDirectory=eyvan-native\nRuntimeDirectoryMode=0700\n"
        f"Environment=EYVAN_NATIVE_WORKLOAD_USER={wuser}\nEnvironment=EYVAN_NATIVE_WORKLOAD_GROUP={wuser}\n"
        f"Environment=EYVAN_NATIVE_WORKLOAD_DIRECTORY={wdir}\nEnvironment=XDG_CACHE_HOME={wdir}/.cache\n"
        f"EnvironmentFile={sys_env}\nExecStartPre=/bin/sh -ec {shlex.quote(fetch_sec)}\n"
        f"ExecStart={exec_cmd}\nKillMode=control-group\nRestart=always\nRestartSec=2\n\n"
        "[Install]\nWantedBy=multi-user.target"
    )
    lines = ["#!/bin/bash", "set -euo pipefail"]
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
            f"gcloud storage cp {shlex.quote(binary_uri)} {shlex.quote(staged)}",
            f"printf '%s\\n' {shlex.quote(f'{digest}  {staged}')} | sha256sum --check --strict -",
            f"install -m 0755 {shlex.quote(staged)} {shlex.quote(bin_path)}",
            f"printf '%s' {shlex.quote(shim_b64)} | base64 --decode > {shlex.quote(shim_path)}",
            f"chmod 0644 {shlex.quote(shim_path)}",
            "systemd_version=$(systemctl --version | awk 'NR == 1 { print $2 }')",
            "systemd_exit_type_cgroup=0",
            'if [ "${systemd_version}" -ge 250 ] 2>/dev/null; then systemd_exit_type_cgroup=1; fi',
            f"printf 'EYVAN_SYSTEMD_EXIT_TYPE_CGROUP=%s\\n' \"${{systemd_exit_type_cgroup}}\" > {sys_env}",
            f"chmod 0644 {sys_env}",
            *env_lines,
            f"getent group {wuser} >/dev/null 2>&1 || groupadd --system {wuser}",
            f"id -u {wuser} >/dev/null 2>&1 || useradd --system --gid {wuser} "
            f"--home-dir {wdir} --create-home --shell /usr/sbin/nologin {wuser}",
            f"install -d -o {wuser} -g {wuser} -m 0750 {wdir} {wdir}/.cache",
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
