# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Health, build-identity, and fallback-mode checks for Eyvan Rust data-plane binaries.

Eyvan ships optional Rust data-plane binaries (``eyvan-gateway``, ``eyvan-tracker``,
``eyvan-native-worker``) and an optional PyO3 scheduler accelerator (``eyvancore``)
while preserving full pure-Python fallback paths when they are not installed.

This module inspects availability, executable permissions, native-vs-Python-script
identity, CLI ``--version`` health, optional live ``/api/v1/build`` identity
agreement, and fallback mode without introducing any new environment variables.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import stat
import subprocess
import typing as tp
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import httpx

import eyvan
from eyvan._internal.plane_tls import control_plane_httpx_options

#: One check result as ``DoctorCommandService`` consumes it:
#: ``(name, status, detail, remedy)``.
BinaryPreflightOutcome = tuple[str, str, str, str]

#: Magic prefixes for native compiled binaries (ELF, Mach-O 32/64/universal, PE).
_NATIVE_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"MZ",
)

#: Extract a dotted semantic version token from ``--version`` output.
_VERSION_TOKEN_RE = re.compile(r"\b([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)\b")

#: Maximum characters kept from one diagnostic line emitted by ``--version``.
_MAX_VERSION_LINE_CHARS = 200

#: Optional accelerator check name.
EYVANCORE_CHECK_NAME = "accelerator-eyvancore"


class BinaryMode(str, Enum):  # noqa: UP042 -- match doctor.CheckStatus string rendering
    """Active runtime mode observed for one data-plane component."""

    RUST_NATIVE = "rust-native"
    RUST_PYO3 = "rust-pyo3"
    PYTHON_FALLBACK = "python-fallback"
    DEGRADED = "degraded"


@dataclass(frozen=True, slots=True)
class DataPlaneBinarySpec:
    """Static metadata describing one optional Rust data-plane binary."""

    binary_name: str
    check_name: str
    fallback_runtime: str
    build_path: str = "/api/v1/build"


#: Ordered specifications for all three Rust data-plane binaries.
DATA_PLANE_BINARIES: tuple[DataPlaneBinarySpec, ...] = (
    DataPlaneBinarySpec(
        binary_name="eyvan-gateway",
        check_name="binary-eyvan-gateway",
        fallback_runtime="pure-Python InferenceRouterRuntime",
    ),
    DataPlaneBinarySpec(
        binary_name="eyvan-tracker",
        check_name="binary-eyvan-tracker",
        fallback_runtime="pure-Python eyvan.track.tracker",
    ),
    DataPlaneBinarySpec(
        binary_name="eyvan-native-worker",
        check_name="binary-eyvan-native-worker",
        fallback_runtime="pure-Python eyvan-native-worker",
    ),
)

BINARY_CHECK_NAMES: tuple[str, ...] = (
    *(spec.check_name for spec in DATA_PLANE_BINARIES),
    EYVANCORE_CHECK_NAME,
)


@dataclass(frozen=True, slots=True)
class BinaryHealthReport:
    """Structured inspection result for one data-plane binary or extension."""

    check_name: str
    component: str
    status: str
    mode: BinaryMode
    detail: str
    remedy: str = ""
    path: Path | None = None
    executable: bool = False
    is_native_binary: bool = False
    cli_version: str | None = None
    build_identity: dict[str, object] | None = None

    def as_outcome(self) -> BinaryPreflightOutcome:
        """Convert to the ``(name, status, detail, remedy)`` tuple used by doctor."""

        return (self.check_name, self.status, self.detail, self.remedy)


def default_binary_search_dirs() -> tuple[Path, ...]:
    """Return deterministic local directories to inspect before ``PATH``.

    Inspects the packaged ``eyvan/_bin`` directory and, inside a source checkout,
    ``libs/eyvan/rust/target/{release,debug}``. Reads no custom environment
    variables.
    """

    package_dir = Path(eyvan.__file__).resolve().parent
    candidates: list[Path] = [package_dir / "_bin"]
    package_root = package_dir.parent
    rust_dir = package_root / "rust"
    rust_target = rust_dir / "target"
    candidates.append(rust_target / "release")
    candidates.append(rust_target / "debug")
    for spec in DATA_PLANE_BINARIES:
        crate_target = rust_dir / "crates" / spec.binary_name / "target"
        candidates.append(crate_target / "release")
        candidates.append(crate_target / "debug")
    seen: list[Path] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


def is_native_executable_file(path: Path) -> bool:
    """Return whether ``path`` starts with a native ELF, Mach-O, or PE header.

    Distinguishes compiled Rust executables from Python console-script wrappers
    (which begin with ``#!``) that share the same command name in a virtualenv.
    """

    try:
        with path.open("rb") as handle:
            header = handle.read(4)
    except OSError:
        return False
    if not header or header.startswith(b"#!"):
        return False
    return any(header.startswith(prefix) for prefix in _NATIVE_MAGIC_PREFIXES)


def _is_executable_regular_file(path: Path) -> bool:
    """Return whether ``path`` is a regular file with execute permission."""

    try:
        metadata = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(metadata.st_mode) and os.access(path, os.X_OK)


def discover_binary_candidate(
    binary_name: str,
    *,
    search_dirs: tp.Sequence[Path] | None = None,
    which: tp.Callable[[str], str | None] | None = None,
) -> tuple[Path | None, bool, bool]:
    """Locate ``binary_name`` and classify its permissions and binary format.

    Returns:
        ``(path, executable, is_native)`` prioritizing compiled native binaries
        in ``search_dirs`` and ``PATH`` ahead of Python console-script fallbacks.
    """

    directories = tuple(default_binary_search_dirs() if search_dirs is None else search_dirs)
    which_fn = shutil.which if which is None else which
    non_executable_native: Path | None = None
    fallback_script: tuple[Path, bool] | None = None

    for directory in directories:
        candidate = directory / binary_name
        try:
            metadata = candidate.stat()
        except OSError:
            continue
        if not stat.S_ISREG(metadata.st_mode):
            continue
        native = is_native_executable_file(candidate)
        executable = os.access(candidate, os.X_OK)
        if native and executable:
            return candidate, True, True
        if native and non_executable_native is None:
            non_executable_native = candidate
        elif not native and fallback_script is None:
            fallback_script = (candidate, executable)

    discovered = which_fn(binary_name)
    if discovered:
        resolved = Path(discovered)
        executable = _is_executable_regular_file(resolved)
        native = is_native_executable_file(resolved)
        if native and executable:
            return resolved, True, True
        if native and non_executable_native is None:
            non_executable_native = resolved
        elif not native and fallback_script is None:
            fallback_script = (resolved, executable)

    if non_executable_native is not None:
        return non_executable_native, False, True
    if fallback_script is not None:
        return fallback_script[0], fallback_script[1], False
    return None, False, False


def probe_binary_version(path: Path, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Invoke ``<path> --version`` and return ``(succeeded, single_line_summary)``."""

    try:
        completed = subprocess.run(
            (str(path), "--version"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout_s:.1f}s running `--version`"
    except OSError as error:
        return False, f"could not execute: {error}"

    combined = (completed.stdout or "").strip() or (completed.stderr or "").strip()
    first_line = combined.splitlines()[0].strip() if combined else ""
    if len(first_line) > _MAX_VERSION_LINE_CHARS:
        first_line = first_line[: _MAX_VERSION_LINE_CHARS - 3] + "..."

    if completed.returncode != 0:
        detail = first_line or f"exited with status {completed.returncode}"
        return False, f"`--version` failed (exit {completed.returncode}): {detail}"
    if not first_line:
        return False, "`--version` exited 0 with empty output"
    return True, first_line


def _extract_version_token(text: str | None) -> str | None:
    if not text:
        return None
    match = _VERSION_TOKEN_RE.search(text)
    return match.group(1) if match else None


def probe_build_endpoint(
    base_url: str,
    *,
    path: str = "/api/v1/build",
    bearer_token: str | None = None,
    timeout_s: float = 2.0,
    http_get: tp.Callable[..., httpx.Response] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, dict[str, object] | None, str]:
    """Query a live component's ``/api/v1/build`` endpoint without leaking tokens.

    Returns:
        ``(outcome, payload, note)`` where ``outcome`` is one of ``"ok"``,
        ``"auth_required"``, ``"unsupported"``, or ``"error"``.
    """

    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    headers: dict[str, str] = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    try:
        if http_get is not None:
            response = http_get(url, headers=headers, timeout=timeout_s)
        else:
            client_kwargs: dict[str, tp.Any] = {
                "timeout": timeout_s,
                "trust_env": False,
                "follow_redirects": False,
                **control_plane_httpx_options(),
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            with httpx.Client(**client_kwargs) as client:
                response = client.get(url, headers=headers)
    except (httpx.HTTPError, OSError, ValueError) as error:
        return "error", None, f"{type(error).__name__}: {error}"

    if response.status_code in {401, 403}:
        return "auth_required", None, f"HTTP {response.status_code} (authentication required)"
    if response.status_code == 404:
        return "unsupported", None, "HTTP 404 (/api/v1/build not exposed)"
    if not response.is_success:
        return "error", None, f"HTTP {response.status_code}"

    try:
        payload = response.json()
    except ValueError as error:
        return "error", None, f"invalid JSON from {path}: {error}"
    if not isinstance(payload, dict):
        return "error", None, f"unexpected JSON shape from {path}"
    return "ok", payload, ""


def _format_build_summary(payload: tp.Mapping[str, object]) -> str:
    parts: list[str] = []
    version = payload.get("version")
    if isinstance(version, str) and version.strip():
        parts.append(f"version={version.strip()}")
    origin = payload.get("origin") or payload.get("runtime")
    if isinstance(origin, str) and origin.strip():
        parts.append(f"origin={origin.strip()}")
    digest = payload.get("source_digest") or payload.get("git_sha")
    if isinstance(digest, str) and digest.strip():
        compact = digest.strip()
        if len(compact) > 19:
            compact = compact[:19] + "..."
        parts.append(f"digest={compact}")
    return ", ".join(parts) if parts else "build identity answered"


def _inspect_fallback_report(
    spec: DataPlaneBinarySpec,
    *,
    detail: str,
    path: Path | None,
    executable: bool,
    build_endpoint_url: str | None,
    bearer_token: str | None,
    build_probe_fn: tp.Callable[..., tuple[str, dict[str, object] | None, str]],
) -> BinaryHealthReport:
    """Build a fallback report and probe ``/api/v1/build`` when an endpoint is given."""

    build_identity: dict[str, object] | None = None
    if build_endpoint_url:
        outcome, payload, note = build_probe_fn(
            build_endpoint_url,
            path=spec.build_path,
            bearer_token=bearer_token,
        )
        if outcome == "ok" and payload is not None:
            build_identity = payload
            detail += f"; live /api/v1/build ({_format_build_summary(payload)})"
        elif outcome == "error":
            return BinaryHealthReport(
                check_name=spec.check_name,
                component=spec.binary_name,
                status="warn",
                mode=BinaryMode.DEGRADED,
                detail=f"{detail}; live /api/v1/build probe failed: {note}",
                remedy=f"confirm {spec.binary_name} is healthy at {build_endpoint_url}",
                path=path,
                executable=executable,
                is_native_binary=False,
            )
        elif note:
            detail += f"; live /api/v1/build: {note}"
    return BinaryHealthReport(
        check_name=spec.check_name,
        component=spec.binary_name,
        status="pass",
        mode=BinaryMode.PYTHON_FALLBACK,
        detail=detail,
        path=path,
        executable=executable,
        is_native_binary=False,
        build_identity=build_identity,
    )


def inspect_data_plane_binary(
    spec: DataPlaneBinarySpec,
    *,
    search_dirs: tp.Sequence[Path] | None = None,
    which: tp.Callable[[str], str | None] | None = None,
    version_probe: tp.Callable[[Path], tuple[bool, str]] | None = None,
    build_endpoint_url: str | None = None,
    bearer_token: str | None = None,
    build_probe: tp.Callable[..., tuple[str, dict[str, object] | None, str]] | None = None,
) -> BinaryHealthReport:
    """Inspect one Rust data-plane binary's presence, permissions, version, and fallback mode."""

    version_probe_fn = probe_binary_version if version_probe is None else version_probe
    build_probe_fn = probe_build_endpoint if build_probe is None else build_probe
    path, executable, is_native = discover_binary_candidate(
        spec.binary_name,
        search_dirs=search_dirs,
        which=which,
    )

    if path is None:
        return _inspect_fallback_report(
            spec,
            detail=(
                f"fallback: {spec.fallback_runtime} active; native Rust binary {spec.binary_name!r} is not installed"
            ),
            path=None,
            executable=False,
            build_endpoint_url=build_endpoint_url,
            bearer_token=bearer_token,
            build_probe_fn=build_probe_fn,
        )

    if is_native and not executable:
        return BinaryHealthReport(
            check_name=spec.check_name,
            component=spec.binary_name,
            status="warn",
            mode=BinaryMode.DEGRADED,
            detail=(f"native Rust binary {path} lacks execute permission; falling back to {spec.fallback_runtime}"),
            remedy=f"grant execute permission with `chmod +x {path}`",
            path=path,
            executable=False,
            is_native_binary=True,
        )

    if not is_native:
        if not executable:
            return BinaryHealthReport(
                check_name=spec.check_name,
                component=spec.binary_name,
                status="warn",
                mode=BinaryMode.DEGRADED,
                detail=f"Python fallback script {path} lacks execute permission",
                remedy=f"restore execute permission with `chmod +x {path}` or reinstall `eyvan`",
                path=path,
                executable=False,
                is_native_binary=False,
            )
        return _inspect_fallback_report(
            spec,
            detail=(
                f"fallback: {spec.fallback_runtime} active via Python script {path}; "
                f"native Rust binary {spec.binary_name!r} is not installed"
            ),
            path=path,
            executable=True,
            build_endpoint_url=build_endpoint_url,
            bearer_token=bearer_token,
            build_probe_fn=build_probe_fn,
        )

    ok, version_line = version_probe_fn(path)
    if not ok:
        return BinaryHealthReport(
            check_name=spec.check_name,
            component=spec.binary_name,
            status="fail",
            mode=BinaryMode.DEGRADED,
            detail=f"native Rust binary {path} is broken: {version_line}",
            remedy=(
                f"rebuild {spec.binary_name} for this host platform or remove {path} "
                f"to fall back to {spec.fallback_runtime}"
            ),
            path=path,
            executable=True,
            is_native_binary=True,
        )

    detail = f"rust-native: {path} ({version_line})"
    build_identity = None
    if build_endpoint_url:
        outcome, payload, note = build_probe_fn(
            build_endpoint_url,
            path=spec.build_path,
            bearer_token=bearer_token,
        )
        if outcome == "ok" and payload is not None:
            build_identity = payload
            local_ver = _extract_version_token(version_line)
            remote_raw = payload.get("version")
            remote_ver = _extract_version_token(remote_raw) if isinstance(remote_raw, str) else None
            build_summary = _format_build_summary(payload)
            if local_ver and remote_ver and local_ver != remote_ver:
                return BinaryHealthReport(
                    check_name=spec.check_name,
                    component=spec.binary_name,
                    status="warn",
                    mode=BinaryMode.DEGRADED,
                    detail=(
                        f"build skew for {spec.binary_name}: local binary {path} reports {local_ver} "
                        f"but live /api/v1/build reports {remote_ver} ({build_summary})"
                    ),
                    remedy=f"restart or redeploy {spec.binary_name} so the running process matches {path}",
                    path=path,
                    executable=True,
                    is_native_binary=True,
                    cli_version=version_line,
                    build_identity=payload,
                )
            detail += f"; live /api/v1/build ({build_summary})"
        elif outcome == "error":
            return BinaryHealthReport(
                check_name=spec.check_name,
                component=spec.binary_name,
                status="warn",
                mode=BinaryMode.DEGRADED,
                detail=f"{detail}; live /api/v1/build probe failed: {note}",
                remedy=f"confirm {spec.binary_name} is reachable at {build_endpoint_url}",
                path=path,
                executable=True,
                is_native_binary=True,
                cli_version=version_line,
            )
        elif note:
            detail += f"; live /api/v1/build: {note}"

    return BinaryHealthReport(
        check_name=spec.check_name,
        component=spec.binary_name,
        status="pass",
        mode=BinaryMode.RUST_NATIVE,
        detail=detail,
        path=path,
        executable=True,
        is_native_binary=True,
        cli_version=version_line,
        build_identity=build_identity,
    )


def inspect_eyvancore_accelerator(
    *,
    find_spec: tp.Callable[[str], object | None] | None = None,
    import_module: tp.Callable[[str], object] | None = None,
) -> BinaryHealthReport:
    """Inspect the optional PyO3 ``eyvancore`` scheduler extension and fallback status."""

    find_spec_fn = importlib.util.find_spec if find_spec is None else find_spec
    import_module_fn = importlib.import_module if import_module is None else import_module
    spec = find_spec_fn("eyvancore")
    if spec is None:
        return BinaryHealthReport(
            check_name=EYVANCORE_CHECK_NAME,
            component="eyvancore",
            status="pass",
            mode=BinaryMode.PYTHON_FALLBACK,
            detail="fallback: pure-Python Scheduler active; optional Rust eyvancore extension is not installed",
        )

    try:
        module = import_module_fn("eyvancore")
    except (ImportError, OSError) as error:
        return BinaryHealthReport(
            check_name=EYVANCORE_CHECK_NAME,
            component="eyvancore",
            status="fail",
            mode=BinaryMode.DEGRADED,
            detail=(
                f"optional Rust extension eyvancore is installed but failed to import: {type(error).__name__}: {error}"
            ),
            remedy=(
                "reinstall a matching eyvancore wheel for this Python/platform, "
                "or uninstall it to use the pure-Python Scheduler fallback"
            ),
        )

    version = getattr(module, "__version__", None)
    origin_raw = getattr(module, "__file__", None) or getattr(spec, "origin", None)
    origin_path = Path(origin_raw) if isinstance(origin_raw, str) and origin_raw not in {"", "namespace"} else None
    has_scheduler_symbol = any(
        hasattr(module, attr)
        for attr in ("schedule_snapshot", "schedule", "schedule_json", "PyScheduler", "Scheduler", "pick_chips")
    )
    if not has_scheduler_symbol:
        return BinaryHealthReport(
            check_name=EYVANCORE_CHECK_NAME,
            component="eyvancore",
            status="warn",
            mode=BinaryMode.DEGRADED,
            detail=(
                "eyvancore module imported but exposes no recognized scheduler entrypoint; "
                "falling back to pure-Python Scheduler"
            ),
            remedy="verify no empty local `eyvancore` directory shadows the compiled PyO3 extension",
            path=origin_path,
            executable=False,
            is_native_binary=False,
            cli_version=str(version) if isinstance(version, str) else None,
        )

    version_text = str(version) if isinstance(version, str) and version.strip() else "unknown"
    location = f" ({origin_path})" if origin_path is not None else ""
    return BinaryHealthReport(
        check_name=EYVANCORE_CHECK_NAME,
        component="eyvancore",
        status="pass",
        mode=BinaryMode.RUST_PYO3,
        detail=f"rust-pyo3: eyvancore {version_text} active{location}",
        path=origin_path,
        executable=True,
        is_native_binary=True,
        cli_version=version_text,
    )


def check_data_plane_binaries(
    *,
    search_dirs: tp.Sequence[Path] | None = None,
    which: tp.Callable[[str], str | None] | None = None,
    version_probe: tp.Callable[[Path], tuple[bool, str]] | None = None,
    endpoint_urls: tp.Mapping[str, str] | None = None,
    bearer_tokens: tp.Mapping[str, str] | None = None,
    build_probe: tp.Callable[..., tuple[str, dict[str, object] | None, str]] | None = None,
    find_spec: tp.Callable[[str], object | None] | None = None,
    import_module: tp.Callable[[str], object] | None = None,
) -> tuple[BinaryPreflightOutcome, ...]:
    """Run health checks for all Rust data-plane binaries and optional ``eyvancore``."""

    endpoints = endpoint_urls or {}
    tokens = bearer_tokens or {}
    reports: list[BinaryHealthReport] = [
        inspect_data_plane_binary(
            spec,
            search_dirs=search_dirs,
            which=which,
            version_probe=version_probe,
            build_endpoint_url=endpoints.get(spec.binary_name),
            bearer_token=tokens.get(spec.binary_name),
            build_probe=build_probe,
        )
        for spec in DATA_PLANE_BINARIES
    ]
    reports.append(
        inspect_eyvancore_accelerator(
            find_spec=find_spec,
            import_module=import_module,
        )
    )
    return tuple(report.as_outcome() for report in reports)


__all__ = (
    "BINARY_CHECK_NAMES",
    "DATA_PLANE_BINARIES",
    "EYVANCORE_CHECK_NAME",
    "BinaryHealthReport",
    "BinaryMode",
    "BinaryPreflightOutcome",
    "DataPlaneBinarySpec",
    "check_data_plane_binaries",
    "default_binary_search_dirs",
    "discover_binary_candidate",
    "inspect_data_plane_binary",
    "inspect_eyvancore_accelerator",
    "is_native_executable_file",
    "probe_binary_version",
    "probe_build_endpoint",
)
