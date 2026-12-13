# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Local-environment preflight checks for ``eyvan doctor``."""

from __future__ import annotations

import contextlib
import errno
import os
import pathlib
import shutil
import socket
import subprocess
import typing as tp
from urllib.parse import urlsplit
from urllib.request import url2pathname

import httpx

from eyvan._internal.plane_tls import control_plane_httpx_options
from eyvan._internal.subprocess_env import provider_cli_env
from eyvan.capacity.providers.gcp.compute_instances import GcloudError, GcloudNativeWorkerSecretStore
from eyvan.capacity.providers.gcp.runtime.profile import (
    DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH,
    GcpNativeRuntimeProfileError,
    GcpNativeRuntimeProfileStore,
)
from eyvan.config import EyvanSettings
from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.server.local.daemon import LocalDaemonPaths, LocalDaemonTarget, serving_runtime_profile_path

PreflightOutcome = tuple[str, str, str, str]

_NO_GCLOUD = "not applicable: gcloud is not installed; only GCP fleets need it"
_BAD_STORE_REMEDY = "correct its directory permissions or point EYVAN_ARTIFACT_STORE_URI elsewhere"


def gcloud_run(argv: tuple[str, ...]) -> tuple[bool, str]:
    """Run one gcloud command and return ``(succeeded, single_line_diagnostic)``."""
    if shutil.which("gcloud") is None:
        return False, "gcloud is not installed or not on PATH"
    try:
        res = subprocess.run(
            ("gcloud", *argv), capture_output=True, text=True, timeout=30, check=False, env=provider_cli_env()
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"gcloud {' '.join(argv)} could not run: {error}"
    if res.returncode != 0:
        lines = (res.stderr or res.stdout or "").strip().splitlines()
        return False, lines[0] if lines else f"gcloud {' '.join(argv)} exited {res.returncode}"
    return True, (res.stdout or "").strip()


def _gcp_project() -> str | None:
    ok, output = gcloud_run(("config", "get-value", "project"))
    return output if ok and output and output != "(unset)" else None


def _out(name: str, status: str, detail: str, remedy: str = "") -> PreflightOutcome:
    return (name, status, detail, remedy)


def _writable_dir(path: pathlib.Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def check_gcloud_authentication() -> PreflightOutcome:
    """Preflight the active gcloud identity."""
    name = "gcloud-authentication"
    if shutil.which("gcloud") is None:
        return (name, "pass", _NO_GCLOUD, "")
    ok, output = gcloud_run(("auth", "print-access-token"))
    if ok:
        return (name, "pass", f"an access token is available for {_gcp_project() or 'the active account'}", "")
    remedy = "run `gcloud auth application-default login` (API access) or `gcloud auth login` (CLI access)"
    return (name, "fail", f"no usable gcloud credential: {output}", remedy)


def check_secret_manager_bind() -> PreflightOutcome:
    """Preflight Secret Manager IAM binding permission required by native bootstrap."""
    name = "secret-manager-bind-permission"
    if shutil.which("gcloud") is None:
        return (name, "pass", _NO_GCLOUD, "")
    if not (project := _gcp_project()):
        return (name, "pass", "not applicable: no gcloud project is selected", "")
    try:
        allowed, denial = GcloudNativeWorkerSecretStore().caller_bind_state(project=project)
    except GcloudError as error:
        return (name, "fail", str(error), "")
    if allowed:
        return (name, "pass", f"the active account can bind cell secrets in {project}", "")
    if denial is not None:
        return (name, "fail", denial, "")
    detail = (
        f"could not determine whether the active account can bind cell secrets in {project} "
        "(no token, or the Secret Manager API was unreachable); the fleet verifies this before creating anything"
    )
    return (name, "warn", detail, "")


def effective_artifact_store_uri(settings: EyvanSettings, base_url: str | None = None) -> str:
    """Resolve the managed artifact store URI for ``base_url``."""
    if "EYVAN_ARTIFACT_STORE_URI" in os.environ or settings.artifact_store_uri != EyvanSettings().artifact_store_uri:
        return settings.artifact_store_uri
    if base_url:
        with contextlib.suppress(ValueError):
            if (target := LocalDaemonTarget.from_endpoint(ControlPlaneEndpoint.parse(base_url))) is not None:
                return LocalDaemonPaths().profile(target).artifact_store_uri
    return settings.artifact_store_uri


def check_artifact_store(settings: EyvanSettings, base_url: str | None = None) -> PreflightOutcome:
    """Preflight the configured artifact store: gs:// reachability or local writability."""
    name = "artifact-store"
    uri = effective_artifact_store_uri(settings, base_url)
    fix = "correct EYVAN_ARTIFACT_STORE_URI"
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return _out(name, "fail", "configured artifact store URI is malformed", fix)
    if uri.startswith("gs://"):
        bucket = f"gs://{parsed.netloc}"
        if shutil.which("gcloud") is None:
            rem = "install gcloud to run the bucket preflight, or verify access with the runtime's storage credentials"
            return _out(name, "warn", f"cannot verify configured artifact bucket {bucket}: gcloud is not installed", rem)
        ok, output = gcloud_run(("storage", "buckets", "describe", bucket, "--format=value(name)"))
        if ok:
            return _out(name, "pass", f"{bucket} is reachable")
        rem = "create it (`gcloud storage buckets create gs://NAME`) or grant the active account storage.objects access"
        return _out(name, "fail", f"artifact bucket {bucket} is not reachable: {output}", rem)
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost") or parsed.query or parsed.fragment:
            return _out(name, "fail", "file managed artifact URIs must be local paths without query or fragment", fix)
        local_path = url2pathname(parsed.path)
    elif parsed.scheme and not (len(parsed.scheme) == 1 and uri[1] == ":"):
        return _out(name, "fail", "managed artifact storage requires a gs:// URI, a file:// URI, or a local path", fix)
    else:
        local_path = uri
    local = pathlib.Path(local_path).expanduser()
    try:
        if local.exists():
            if _writable_dir(local):
                return _out(name, "pass", f"{local} exists and has write and search access")
            msg = f"local artifact store {local} is not a directory with write and search access"
            return _out(name, "fail", msg, _BAD_STORE_REMEDY)
        parent = local
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if _writable_dir(parent):
            msg = (
                f"{local} does not exist yet and its parent has write and search access; the plane creates it on startup"
            )
            return _out(name, "pass", msg)
    except OSError:
        msg = f"cannot inspect local artifact store {local}; check directory search permissions and filesystem access"
        return _out(name, "fail", msg, _BAD_STORE_REMEDY)
    msg = (
        f"local artifact store {local} is missing and cannot be created: "
        f"{parent} lacks directory write and search access"
    )
    return _out(name, "fail", msg, f"create it (`mkdir -p {local}`) or point EYVAN_ARTIFACT_STORE_URI elsewhere")


def check_runtime_profile(base_url: str | None = None) -> PreflightOutcome:
    """Preflight the GCP native runtime profile: present, parseable, and safe."""
    name = "runtime-profile"
    path = serving_or_default_runtime_profile(base_url)
    if not path.expanduser().exists():
        msg = (
            "not applicable: no GCP native runtime profile; "
            "run `eyvan runtime init` when you stand up a GCP-native fleet"
        )
        return _out(name, "pass", msg)
    try:
        profile = GcpNativeRuntimeProfileStore(path).load()
    except (GcpNativeRuntimeProfileError, ValueError, OSError) as error:
        rem = "re-run `eyvan runtime init` to rewrite it; the profile pins the artifact root and secrets"
        return _out(name, "fail", f"the runtime profile at {path} is unreadable or unsafe: {error}", rem)
    return _out(name, "pass", f"profile for project {profile.project_id} with artifact root {profile.artifact_root_uri}")


def serving_or_default_runtime_profile(base_url: str | None) -> pathlib.Path:
    """Return the runtime profile served by ``base_url``, else the default path."""
    if base_url:
        with contextlib.suppress(ValueError):
            if (serving := serving_runtime_profile_path(base_url)) is not None:
                return serving
    return DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH


def check_control_plane_port(base_url: str) -> PreflightOutcome:
    """Preflight the port a local plane would bind: free, serving, or squatted."""
    name = "control-plane-port"
    if not base_url:
        return _out(name, "pass", "not applicable: no control-plane URL is configured, so there is no local port")
    parsed = urlsplit(base_url)
    host = parsed.hostname or ""
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return _out(name, "pass", f"not applicable: {base_url!r} does not carry a usable port")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        msg = f"not applicable: the configured endpoint {host} is remote; its port is the remote host's concern"
        return _out(name, "pass", msg)
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    unknown = _out(name, "warn", f"could not determine whether {host}:{port} is available for a control plane to bind")
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(2)
            conn_err = probe.connect_ex((host, port))
    except OSError:
        return unknown
    if conn_err in {errno.EACCES, errno.EPERM, errno.ETIMEDOUT}:
        return unknown
    if conn_err != 0:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as binder:
                binder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                binder.bind((host, port))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                return unknown
            msg = f"{host}:{port} is occupied even though no TCP listener answered; a control plane cannot bind it"
            return _out(name, "fail", msg, f"find the holder with `lsof -i :{port}` or start the server on another port")
        return _out(name, "pass", f"{host}:{port} is free for a control plane to bind")
    authority = f"[{host}]" if ":" in host else host
    try:
        health = httpx.get(
            f"{parsed.scheme or 'http'}://{authority}:{port}/api/v1/health",
            timeout=3.0,
            trust_env=False,
            **tp.cast(tp.Any, control_plane_httpx_options()),
        )
        serving = health.status_code == 200 and '"controller"' in health.text
    except (OSError, ValueError, httpx.HTTPError):
        return _out(name, "warn", f"{host}:{port} is occupied but could not verify its control-plane health")
    if serving:
        return _out(name, "pass", f"an Eyvan control plane already answers on {host}:{port}")
    rem = (
        f"free the port (find the holder with `lsof -i :{port}`), point the client at the real plane with "
        "`eyvan use FLEET`, or start the server on another port with `eyvan-server --port PORT`"
    )
    return _out(name, "fail", f"{host}:{port} is occupied by a process that is not an Eyvan control plane", rem)
