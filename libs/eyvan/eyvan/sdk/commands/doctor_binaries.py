# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Health, build-identity, and fallback-mode checks for Eyvan Rust data-plane binaries."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import stat
import subprocess
import typing as tp
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

if tp.TYPE_CHECKING:
    import httpx

BinaryPreflightOutcome = tuple[str, str, str, str]

_NATIVE_MAGIC_PREFIXES = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"MZ",
)
_VERSION_TOKEN_RE = re.compile(r"\b([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)\b")
_MAX_VERSION_LINE_CHARS = 200
EYVANCORE_CHECK_NAME = "accelerator-eyvancore"
_SCHEDULER_SYMBOLS = ("schedule_snapshot", "schedule", "schedule_json", "PyScheduler", "Scheduler", "pick_chips")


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

    def report(self, status: str, mode: BinaryMode, detail: str, remedy: str = "", **kw: tp.Any) -> BinaryHealthReport:
        return BinaryHealthReport(self.check_name, self.binary_name, status, mode, detail, remedy, **kw)


DATA_PLANE_BINARIES: tuple[DataPlaneBinarySpec, ...] = (
    DataPlaneBinarySpec("eyvan-gateway", "binary-eyvan-gateway", "pure-Python InferenceRouterRuntime"),
    DataPlaneBinarySpec("eyvan-tracker", "binary-eyvan-tracker", "pure-Python eyvan.track.tracker"),
    DataPlaneBinarySpec("eyvan-native-worker", "binary-eyvan-native-worker", "pure-Python eyvan-native-worker"),
)
BINARY_CHECK_NAMES: tuple[str, ...] = (*(spec.check_name for spec in DATA_PLANE_BINARIES), EYVANCORE_CHECK_NAME)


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
        return (self.check_name, self.status, self.detail, self.remedy)


def default_binary_search_dirs() -> tuple[Path, ...]:
    """Return deterministic local directories inspected before ``PATH``."""
    import eyvan

    pkg = Path(eyvan.__file__).resolve().parent
    rust = pkg.parent / "rust"
    dirs = [pkg / "_bin", rust / "target" / "release", rust / "target" / "debug"]
    for spec in DATA_PLANE_BINARIES:
        t = rust / "crates" / spec.binary_name / "target"
        dirs.extend((t / "release", t / "debug"))
    return tuple(dict.fromkeys(dirs))


def is_native_executable_file(path: Path) -> bool:
    """Return whether ``path`` starts with a native ELF, Mach-O, or PE header."""
    try:
        with path.open("rb") as handle:
            header = handle.read(4)
    except OSError:
        return False
    return bool(header) and not header.startswith(b"#!") and header.startswith(_NATIVE_MAGIC_PREFIXES)


def discover_binary_candidate(
    binary_name: str,
    *,
    search_dirs: tp.Sequence[Path] | None = None,
    which: tp.Callable[[str], str | None] | None = None,
) -> tuple[Path | None, bool, bool]:
    """Locate ``binary_name`` and return ``(path, executable, is_native)``."""
    dirs = default_binary_search_dirs() if search_dirs is None else search_dirs
    candidates: list[tuple[Path, bool]] = [(d / binary_name, False) for d in dirs]
    if discovered := (shutil.which if which is None else which)(binary_name):
        candidates.append((Path(discovered), True))
    non_exec_native: Path | None = None
    fallback: tuple[Path, bool] | None = None
    for candidate, from_which in candidates:
        try:
            is_reg = stat.S_ISREG(candidate.stat().st_mode)
        except OSError:
            is_reg = False
        if not is_reg and not from_which:
            continue
        executable = is_reg and os.access(candidate, os.X_OK)
        native = is_native_executable_file(candidate)
        if native and executable:
            return candidate, True, True
        if native and non_exec_native is None:
            non_exec_native = candidate
        elif not native and fallback is None:
            fallback = (candidate, executable)
    if non_exec_native is not None:
        return non_exec_native, False, True
    return (*fallback, False) if fallback is not None else (None, False, False)


def probe_binary_version(path: Path, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Invoke ``<path> --version`` and return ``(succeeded, single_line_summary)``."""
    try:
        done = subprocess.run(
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
    combined = (done.stdout or "").strip() or (done.stderr or "").strip()
    first = combined.splitlines()[0].strip() if combined else ""
    first = first[: _MAX_VERSION_LINE_CHARS - 3] + "..." if len(first) > _MAX_VERSION_LINE_CHARS else first
    if done.returncode != 0:
        return False, f"`--version` failed (exit {done.returncode}): {first or f'exited with status {done.returncode}'}"
    return (True, first) if first else (False, "`--version` exited 0 with empty output")


def probe_build_endpoint(
    base_url: str,
    *,
    path: str = "/api/v1/build",
    bearer_token: str | None = None,
    timeout_s: float = 2.0,
    http_get: tp.Callable[..., httpx.Response] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, dict[str, object] | None, str]:
    """Query a live component's ``/api/v1/build`` endpoint without leaking tokens."""
    import httpx

    from eyvan._internal.plane_tls import control_plane_httpx_options

    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    try:
        if http_get is not None:
            response = http_get(url, headers=headers, timeout=timeout_s)
        else:
            kw: dict[str, tp.Any] = {"timeout": timeout_s, "trust_env": False, "follow_redirects": False}
            kw.update(control_plane_httpx_options())
            if transport is not None:
                kw["transport"] = transport
            with httpx.Client(**kw) as client:
                response = client.get(url, headers=headers)
    except (httpx.HTTPError, OSError, ValueError) as err:
        return "error", None, f"{type(err).__name__}: {err}"
    if response.status_code in {401, 403}:
        return "auth_required", None, f"HTTP {response.status_code} (authentication required)"
    if response.status_code == 404:
        return "unsupported", None, "HTTP 404 (/api/v1/build not exposed)"
    if not response.is_success:
        return "error", None, f"HTTP {response.status_code}"
    try:
        payload = response.json()
    except ValueError as err:
        return "error", None, f"invalid JSON from {path}: {err}"
    return ("ok", payload, "") if isinstance(payload, dict) else ("error", None, f"unexpected JSON shape from {path}")


def _attach_build_probe(
    spec: DataPlaneBinarySpec,
    base: BinaryHealthReport,
    url: str | None,
    token: str | None,
    probe_fn: tp.Callable[..., tuple[str, dict[str, object] | None, str]],
) -> BinaryHealthReport:
    if not url:
        return base
    outcome, payload, note = probe_fn(url, path=spec.build_path, bearer_token=token)
    if outcome == "ok" and payload is not None:
        fields = (
            ("version", payload.get("version")),
            ("origin", payload.get("origin") or payload.get("runtime")),
            ("digest", payload.get("source_digest") or payload.get("git_sha")),
        )
        parts = [
            f"{k}={t[:19] + '...' if k == 'digest' and len(t) > 19 else t}"
            for k, v in fields
            if isinstance(v, str) and (t := v.strip())
        ]
        summary = ", ".join(parts) if parts else "build identity answered"
        if base.is_native_binary and base.cli_version is not None:
            raw_r = payload.get("version")
            lver = m.group(1) if (m := _VERSION_TOKEN_RE.search(base.cli_version)) else None
            rver = m.group(1) if isinstance(raw_r, str) and (m := _VERSION_TOKEN_RE.search(raw_r)) else None
            if lver and rver and lver != rver:
                msg = (
                    f"build skew for {spec.binary_name}: local binary {base.path} reports {lver} "
                    f"but live /api/v1/build reports {rver} ({summary})"
                )
                rem = f"restart or redeploy {spec.binary_name} so the running process matches {base.path}"
                return replace(
                    base, status="warn", mode=BinaryMode.DEGRADED, detail=msg, remedy=rem, build_identity=payload
                )
        return replace(base, detail=f"{base.detail}; live /api/v1/build ({summary})", build_identity=payload)
    if outcome == "error":
        rem = f"confirm {spec.binary_name} is {'reachable' if base.is_native_binary else 'healthy'} at {url}"
        msg = f"{base.detail}; live /api/v1/build probe failed: {note}"
        return replace(base, status="warn", mode=BinaryMode.DEGRADED, detail=msg, remedy=rem)
    return replace(base, detail=f"{base.detail}; live /api/v1/build: {note}") if note else base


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
    probe_fn = probe_build_endpoint if build_probe is None else build_probe
    path, executable, is_native = discover_binary_candidate(spec.binary_name, search_dirs=search_dirs, which=which)
    if path is not None and not executable:
        msg, rem = (
            (
                f"native Rust binary {path} lacks execute permission; falling back to {spec.fallback_runtime}",
                f"grant execute permission with `chmod +x {path}`",
            )
            if is_native
            else (
                f"Python fallback script {path} lacks execute permission",
                f"restore execute permission with `chmod +x {path}` or reinstall `eyvan`",
            )
        )
        return spec.report("warn", BinaryMode.DEGRADED, msg, rem, path=path, is_native_binary=is_native)
    if path is None or not is_native:
        via = "" if path is None else f" via Python script {path}"
        msg = f"fallback: {spec.fallback_runtime} active{via}; native Rust binary {spec.binary_name!r} is not installed"
        base = spec.report("pass", BinaryMode.PYTHON_FALLBACK, msg, path=path, executable=executable)
        return _attach_build_probe(spec, base, build_endpoint_url, bearer_token, probe_fn)
    ok, ver = (probe_binary_version if version_probe is None else version_probe)(path)
    meta: dict[str, tp.Any] = {"path": path, "executable": True, "is_native_binary": True}
    if not ok:
        rem = (
            f"rebuild {spec.binary_name} for this host platform or remove {path} to fall back to {spec.fallback_runtime}"
        )
        return spec.report("fail", BinaryMode.DEGRADED, f"native Rust binary {path} is broken: {ver}", rem, **meta)
    base = spec.report("pass", BinaryMode.RUST_NATIVE, f"rust-native: {path} ({ver})", cli_version=ver, **meta)
    return _attach_build_probe(spec, base, build_endpoint_url, bearer_token, probe_fn)


def inspect_eyvancore_accelerator(
    *,
    find_spec: tp.Callable[[str], object | None] | None = None,
    import_module: tp.Callable[[str], object] | None = None,
) -> BinaryHealthReport:
    """Inspect the optional PyO3 ``eyvancore`` scheduler extension and fallback status."""

    def _ev(status: str, mode: BinaryMode, detail: str, remedy: str = "", **kw: tp.Any) -> BinaryHealthReport:
        return BinaryHealthReport(EYVANCORE_CHECK_NAME, "eyvancore", status, mode, detail, remedy, **kw)

    if (spec := (importlib.util.find_spec if find_spec is None else find_spec)("eyvancore")) is None:
        msg = "fallback: pure-Python Scheduler active; optional Rust eyvancore extension is not installed"
        return _ev("pass", BinaryMode.PYTHON_FALLBACK, msg)
    try:
        module = (importlib.import_module if import_module is None else import_module)("eyvancore")
    except (ImportError, OSError) as err:
        msg = f"optional Rust extension eyvancore is installed but failed to import: {type(err).__name__}: {err}"
        rem = (
            "reinstall a matching eyvancore wheel for this Python/platform, "
            "or uninstall it to use the pure-Python Scheduler fallback"
        )
        return _ev("fail", BinaryMode.DEGRADED, msg, rem)
    version = getattr(module, "__version__", None)
    raw = getattr(module, "__file__", None) or getattr(spec, "origin", None)
    origin = Path(raw) if isinstance(raw, str) and raw not in {"", "namespace"} else None
    if not any(hasattr(module, attr) for attr in _SCHEDULER_SYMBOLS):
        msg = (
            "eyvancore module imported but exposes no recognized scheduler entrypoint; "
            "falling back to pure-Python Scheduler"
        )
        rem = "verify no empty local `eyvancore` directory shadows the compiled PyO3 extension"
        cv = str(version) if isinstance(version, str) else None
        return _ev("warn", BinaryMode.DEGRADED, msg, rem, path=origin, cli_version=cv)
    ver = str(version) if isinstance(version, str) and version.strip() else "unknown"
    loc = f" ({origin})" if origin is not None else ""
    kw: dict[str, tp.Any] = {"path": origin, "executable": True, "is_native_binary": True, "cli_version": ver}
    return _ev("pass", BinaryMode.RUST_PYO3, f"rust-pyo3: eyvancore {ver} active{loc}", **kw)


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
    ep = endpoint_urls or {}
    tok = bearer_tokens or {}
    c: dict[str, tp.Any] = {"search_dirs": search_dirs, "which": which}
    c |= {"version_probe": version_probe, "build_probe": build_probe}
    reports = [
        inspect_data_plane_binary(s, build_endpoint_url=ep.get(s.binary_name), bearer_token=tok.get(s.binary_name), **c)
        for s in DATA_PLANE_BINARIES
    ]
    reports.append(inspect_eyvancore_accelerator(find_spec=find_spec, import_module=import_module))
    return tuple(r.as_outcome() for r in reports)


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
