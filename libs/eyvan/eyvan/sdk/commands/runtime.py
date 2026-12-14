# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-time local setup and lifecycle commands for Eyvan's native GCP runtime."""

from __future__ import annotations

import base64
import contextlib
import csv
import functools
import hashlib
import importlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import typing as tp
import zipfile
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import click

from eyvan.sdk.commands.common import emit_json, json_option

_imp = importlib.import_module
_o = click.option
_VALIDATION_SECRETS = ("a" * 32, "b" * 32)
_INSTALLER_OWNED = frozenset(
    {"INSTALLER", "RECORD", "RECORD.jws", "RECORD.p7s", "REQUESTED", "direct_url.json", "uv_build.json", "uv_cache.json"}
)
_RT = "eyvan.capacity.providers.gcp.runtime"
_DAEMON = "eyvan.server.local.daemon"
_PROF = f"{_RT}.profile"
_SUP = f"{_RT}.supervisor"
_BOOT = f"{_RT}.bootstrap"
_AUTO = "eyvan.sdk.commands.autoscale"
_EP = "eyvan.sdk.client.endpoint"
_ST = "eyvan.sdk.commands.state"
_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(("DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH", "GcpNativeRuntimeProfileStore"), _PROF),
    **dict.fromkeys(("LocalAgentState", "LocalAgentSupervisor"), _SUP),
    **dict.fromkeys(("autoscale_console", "gcloud_default_project", "is_interactive"), _AUTO),
    "GcpRuntimeBootstrap": _BOOT,
    "LocalDaemonSupervisor": _DAEMON,
    "stale_components": "eyvan.sdk.commands.deployment",
}
_F = click.Path(path_type=Path, dir_okay=False)
_D = click.Path(path_type=Path, file_okay=False)
_PH = "Override the private ~/.eyvan/gcp-native-runtime.json profile path."
_PROFILE_OPT = _o("--profile", "profile_path", type=_F, help=_PH)


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if (mod := _LAZY_ATTRS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals().setdefault(name, getattr(_imp(mod), name))


class NativeWorkerWheelBuildError(OSError):
    """The local Eyvan wheel build required for native workers did not complete."""


class GcpRuntimeInitializationError(RuntimeError):
    """The bootstrapper did not return the complete profile contract required by the CLI."""


class GcpRuntimeRestartError(RuntimeError):
    """A private native GCP runtime cannot be safely restarted."""


class GcpRuntimeDeployError(RuntimeError):
    """A local runtime could not be redeployed from the current source."""


_WERR = NativeWorkerWheelBuildError


class NativeWorkerWheelSource(tp.Protocol):
    """One local Eyvan wheel plus the temporary directory that holds it."""

    def build(self) -> Path: ...
    def close(self) -> None: ...


class _TempWheelBuilder:
    _output_directory: Path | None = None

    def _new_output_dir(self) -> Path:
        self.close()
        self._output_directory = Path(tempfile.mkdtemp(prefix="eyvan-native-worker-"))
        return self._output_directory

    def close(self) -> None:
        out, self._output_directory = self._output_directory, None
        if out is not None:
            shutil.rmtree(out, ignore_errors=True)


class UvNativeWorkerWheelBuilder(_TempWheelBuilder):
    """Build one temporary Eyvan wheel from the installed source checkout."""

    def __init__(self, *, package_root: Path | None = None, runner: tp.Any = None, timeout_s: float = 300.0):
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number")
        if (root := package_root if package_root is not None else _default_package_root()) is None:
            m = "`uv build` needs a directory containing pyproject.toml and this Eyvan is not running from a source "
            m += "checkout; use InstalledDistributionWheelBuilder, which repacks the installed distribution instead"
            raise _WERR(m)
        self.package_root = root.resolve()
        self._runner = runner
        self.timeout_s = float(timeout_s)

    def build(self) -> Path:
        self.close()
        if not self.package_root.is_dir():
            raise _WERR(f"Eyvan package root {self.package_root} does not exist")
        out = self._new_output_dir()
        cmd = ("uv", "build", "--wheel", "--out-dir", str(out), str(self.package_root))
        try:
            env = _imp("eyvan._internal.subprocess_env").provider_cli_env()
            run = self._runner or functools.partial(subprocess.run, env=env)
            done = run(cmd, cwd=self.package_root, check=False, capture_output=True, timeout=self.timeout_s)
        except FileNotFoundError as exc:
            raise _WERR("uv is not installed or is not on PATH") from exc
        except (subprocess.TimeoutExpired, OSError) as exc:
            to = isinstance(exc, subprocess.TimeoutExpired)
            raise _WERR(f"uv build exceeded {self.timeout_s:g}s" if to else f"could not start uv build: {exc}") from exc
        if done.returncode != 0:
            detail = b"\n".join((done.stderr or b"", done.stdout or b"")).decode("utf-8", "replace").strip()
            raise _WERR(f"uv build failed: {detail[:800]}" if detail else "uv build failed")
        if len(wheels := tuple(sorted(out.glob("*.whl")))) != 1:
            raise _WERR(f"uv build must produce exactly one Eyvan wheel, found {len(wheels)} in {out}")
        return wheels[0]


def _default_package_root() -> Path | None:
    if not (f := _imp("eyvan").__file__):
        return None
    root = Path(f).resolve().parent.parent
    return root if (root / "pyproject.toml").is_file() else None


def installed_eyvan_distribution() -> metadata.Distribution:
    """Return the installed distribution providing the currently running ``eyvan``."""
    try:
        dist = metadata.distribution("eyvan")
    except metadata.PackageNotFoundError as exc:
        m = "Eyvan is importable but is not installed as a distribution, so there is nothing to repack into a "
        m += "native-worker wheel; install Eyvan from a wheel or run this command from a source checkout"
        raise _WERR(m) from exc
    installed = Path(str(dist.locate_file("eyvan/__init__.py"))).resolve()
    running = Path(str(_imp("eyvan").__file__)).resolve()
    if installed != running:
        m = f"the installed Eyvan distribution provides {installed}, but this process imported {running}; "
        raise _WERR(f"{m}staging the installed one would deploy code this command is not running")
    return dist


class InstalledDistributionWheelBuilder(_TempWheelBuilder):
    """Deterministically repack the installed Eyvan distribution into a wheel without a source tree."""

    def __init__(self, distribution: metadata.Distribution):
        self._distribution = distribution

    def build(self) -> Path:
        self.close()
        install_root = Path(str(self._distribution.locate_file(""))).resolve()
        if not (record := self._distribution.read_text("RECORD")):
            m = "the installed Eyvan distribution has no RECORD, so its installed files cannot be listed; "
            raise _WERR(f"{m}reinstall Eyvan from a wheel or run this command from a source checkout")
        rows = [tuple(r) for r in csv.reader(record.splitlines()) if r]
        if (dist_info := next((r[0][:-7] for r in rows if r[0].endswith(".dist-info/RECORD")), None)) is None:
            raise _WERR("the installed Eyvan distribution's RECORD does not name its own .dist-info directory")
        lch = {ep.name for ep in self._distribution.entry_points if ep.group in ("console_scripts", "gui_scripts")}
        stray = []
        recorded = []
        for r in rows:
            p = r[0]
            parts = r[0].split("/")
            if p.startswith("/") or ".." in parts:
                if p.rsplit("/", 1)[-1].removesuffix(".exe") not in lch:
                    stray.append(p)
                continue
            skip = not p or "\\" in p or "\x00" in p or any(x in ("", ".") for x in parts) or p.endswith(".pyc")
            if skip or "__pycache__" in parts or (parts[0] == dist_info and "/".join(parts[1:]) in _INSTALLER_OWNED):
                continue
            recorded.append((p, install_root.joinpath(*parts), self._digest(r[1] if len(r) > 1 else "")))
        if stray:
            m = f"the installed Eyvan distribution placed {sorted(stray)[0]} outside its package directory; "
            m += "that file came from a wheel data directory this repack cannot reconstruct, "
            raise _WERR(f"{m}so no native-worker wheel is staged")
        recorded.sort(key=lambda e: e[0])
        if not any(name.startswith("eyvan/") for name, _p, _d in recorded):
            m = f"the Eyvan distribution installed at {install_root} records no packaged module files -- an editable "
            m += "or otherwise source-linked install cannot be repacked; run this command from its source checkout"
            raise _WERR(m)
        wheel_path = self._new_output_dir() / f"{dist_info[:-10]}-{self._tag(install_root / dist_info)}.whl"
        self._write(wheel_path, recorded, dist_info)
        return wheel_path

    def _digest(self, value: str) -> bytes | None:
        alg, sep, enc = value.partition("=")
        if not sep or alg != "sha256":
            return None
        if len(enc) == 64 and all(c in "0123456789abcdef" for c in enc):
            return bytes.fromhex(enc)
        try:
            digest = base64.urlsafe_b64decode(enc + "=" * (-len(enc) % 4))
        except ValueError as exc:
            raise _WERR(f"installed Eyvan RECORD has an undecodable SHA-256 {value!r}") from exc
        if len(digest) != 32:
            raise _WERR(f"installed Eyvan RECORD has a truncated SHA-256 {value!r}")
        return digest

    def _tag(self, dist_info_path: Path) -> str:
        meta = dist_info_path / "WHEEL"
        try:
            lines = meta.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise _WERR(f"could not read {meta}: {exc}") from exc
        tags: list[list[str]] = []
        for raw_k, sep, raw_v in (ln.partition(":") for ln in lines):
            k = raw_k.strip()
            val = raw_v.strip()
            if sep and k == "Root-Is-Purelib" and val.lower() != "true":
                m = f"{meta} declares Root-Is-Purelib {val!r}; a platlib-rooted Eyvan install "
                raise _WERR(f"{m}cannot be repacked without its original .data layout")
            if sep and k == "Tag":
                if len(parts := val.split("-")) != 3 or not all(parts):
                    raise _WERR(f"{meta} declares an unusable wheel tag {val!r}")
                tags.append(parts)
        if not tags:
            raise _WERR(f"{meta} declares no wheel tag to name the repack with")
        return "-".join(".".join(dict.fromkeys(col)) for col in zip(*tags, strict=True))

    def _write(self, wheel_path: Path, recorded: tp.Sequence[tp.Any], dist_info: str) -> None:
        def _zi(name: str) -> zipfile.ZipInfo:
            zi = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            return zi

        rec_lines: list[str] = []
        with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as arc:
            for name, path, expected in recorded:
                try:
                    is_reg = stat.S_ISREG(path.lstat().st_mode)
                    payload = path.read_bytes() if is_reg else b""
                except OSError as exc:
                    raise _WERR(f"installed file {path} recorded as {name} is not readable: {exc}") from exc
                if not is_reg:
                    raise _WERR(f"installed file {path} recorded as {name} must be a regular file")
                digest = hashlib.sha256(payload).digest()
                if expected is not None and digest != expected:
                    m = f"installed file {path} does not match the hash RECORD holds for {name}; "
                    raise _WERR(f"{m}reinstall Eyvan before staging a native-worker wheel")
                arc.writestr(_zi(name), payload)
                enc = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
                rec_lines.append(f"{name},sha256={enc},{len(payload)}")
            rn = f"{dist_info}/RECORD"
            arc.writestr(_zi(rn), ("\n".join([*rec_lines, f"{rn},,"]) + "\n").encode("utf-8"))


def native_worker_wheel_builder() -> NativeWorkerWheelSource:
    """Return a source wheel builder in checkouts, or a distribution repacker when installed."""
    if root := _default_package_root():
        return UvNativeWorkerWheelBuilder(package_root=root)
    return InstalledDistributionWheelBuilder(installed_eyvan_distribution())


def replacement_trusted_callable_projects() -> tuple[str, ...]:
    """Return ``EYVAN_TRUSTED_CALLABLE_PROJECTS`` from the invoking environment."""
    return tuple(p.strip() for p in os.getenv("EYVAN_TRUSTED_CALLABLE_PROJECTS", "").split(",") if p.strip())


@dataclass(frozen=True, slots=True)
class RuntimeInitializationResult:
    """Non-secret result of preparing one local native GCP runtime."""

    profile_path: Path
    profile: tp.Any
    preflight: tp.Any

    def as_document(self) -> dict[str, tp.Any]:
        if (p := self.profile).native_worker_wheel_uri is None:
            raise AssertionError("a staged native runtime profile must include a worker wheel URI")
        cks = [s.value for s in self.preflight.checks]
        d: dict[str, tp.Any] = {"artifact_root_uri": p.artifact_root_uri, "checks": cks}
        d |= {"native_worker_wheel_uri": p.native_worker_wheel_uri, "profile_path": str(self.profile_path)}
        return {**d, "project_id": p.project_id}


@dataclass(frozen=True, slots=True)
class RuntimeRestartResult:
    """Non-secret result of restarting the local native GCP API-and-agent runtime."""

    endpoint: tp.Any
    control_plane: tp.Any
    agent_endpoint: tp.Any
    agent_state: tp.Any
    trusted_callable_projects: tuple[str, ...] = ()

    @property
    def callable_trust_warning(self) -> str | None:
        if self.trusted_callable_projects:
            return None
        return (
            "EYVAN_TRUSTED_CALLABLE_PROJECTS is unset, so this control plane trusts callables only in the "
            "default loopback project; submissions from any other org/project will be refused with 403. "
            "Export it before restarting to keep the previous trust."
        )

    def as_document(self) -> dict[str, tp.Any]:
        cp = self.control_plane
        ag = {"endpoint": self.agent_endpoint.url, "state": self.agent_state.value}
        d: dict[str, tp.Any] = {"agent": ag, "callable_trust_warning": self.callable_trust_warning}
        d |= {"control_plane": {"endpoint": cp.endpoint.url, "pid": cp.pid, "state": cp.state.value}}
        return {**d, "endpoint": self.endpoint.url, "trusted_callable_projects": [*self.trusted_callable_projects]}


@dataclass(frozen=True, slots=True)
class RuntimeDeployResult:
    """Non-secret result of redeploying every local Eyvan component at once."""

    wheel_uri: str
    restart: RuntimeRestartResult
    stale_after: tuple[str, ...]

    def as_document(self) -> dict[str, tp.Any]:
        d = self.restart.as_document()
        return {**d, "native_worker_wheel_uri": self.wheel_uri, "stale_components": [*self.stale_after]}


@dataclass(frozen=True, slots=True)
class RuntimeStopResult:
    """Non-secret result of stopping a locally supervised control plane and cell agent."""

    endpoint: tp.Any
    control_plane: tp.Any
    stopped_pid: int | None = None
    running_unsupervised: bool = False
    agent_endpoint: tp.Any = field(
        default_factory=lambda: _imp(_EP).ControlPlaneEndpoint.parse(_imp(_SUP).DEFAULT_LOCAL_GCP_AGENT_URL)
    )
    agent_stopped_pid: int | None = None
    agent_skipped_other_profile: bool = False

    @property
    def control_plane_stopped(self) -> bool:
        return self.stopped_pid is not None

    @property
    def agent_stopped(self) -> bool:
        return self.agent_stopped_pid is not None

    @property
    def stopped(self) -> bool:
        return self.control_plane_stopped or self.agent_stopped

    def as_document(self) -> dict[str, tp.Any]:
        a_st = "stopped" if self.agent_stopped else "skipped" if self.agent_skipped_other_profile else "not_running"
        cp_st = "stopped" if self.control_plane_stopped else "not_running"
        a_doc = {"endpoint": self.agent_endpoint.url, "pid": self.agent_stopped_pid, "state": a_st}
        cp_doc = {"endpoint": self.control_plane.endpoint.url, "pid": self.stopped_pid, "state": cp_st}
        d: dict[str, tp.Any] = {"agent": a_doc, "control_plane": cp_doc, "endpoint": self.endpoint.url}
        return {**d, "running_unsupervised": self.running_unsupervised, "stopped": self.stopped}


class GcpRuntimeInitializer:
    """Create private runtime credentials once, preflight GCP, and stage Eyvan's worker wheel."""

    def __init__(self, profile_store: tp.Any, bootstrap: tp.Any):
        self._profile_store = profile_store
        self._bootstrap = bootstrap

    def initialize(self, *, project_id: str, artifact_root_uri: str) -> RuntimeInitializationResult:
        prof = self._profile_store.load_or_create(project_id=project_id, artifact_root_uri=artifact_root_uri)
        pre = self._bootstrap.preflight(prof)
        self._bootstrap.ensure_artifact_bucket(prof)
        staged = self._bootstrap.stage_native_worker_wheel(prof)
        if staged.native_worker_wheel_uri is None:
            raise GcpRuntimeInitializationError("native runtime wheel staging completed without a worker wheel URI")
        return RuntimeInitializationResult(profile_path=self._profile_store.save(staged), profile=staged, preflight=pre)


def suggested_runtime_project(*, defaults_path: Path | None, cache_dir: Path | None) -> str | None:
    """Return a valid autoscale project first, else the active gcloud project."""
    auto = _imp("eyvan.capacity.autoscale")
    with contextlib.suppress(ValueError):
        if (d := auto.AutoscaleConfigCache(cache_dir).load_defaults(defaults_path)) and d.project is not None:
            return auto.validate_gcp_project_id(d.project)
    with contextlib.suppress(ValueError):
        if (p := _attr("gcloud_default_project")()) is not None:
            return auto.validate_gcp_project_id(p)
    return None


def normalize_runtime_artifact_root(project_id: str, artifact_root_uri: str) -> str:
    """Validate and normalize an artifact root URI via :class:`GcpNativeRuntimeProfile`."""
    kw = dict(project_id=project_id, artifact_root_uri=artifact_root_uri, agent_shared_secret=_VALIDATION_SECRETS[0])
    return _imp(_PROF).GcpNativeRuntimeProfile(**kw, native_worker_root_secret=_VALIDATION_SECRETS[1]).artifact_root_uri


def _panel(con: tp.Any, body: tp.Any, title: str, border: str) -> None:
    _imp("eyvan.sdk.terminal").print_block(con, _imp("rich.panel").Panel(body, title=title, border_style=border))


def _render_kv(con: tp.Any, title: str, border: str, rows: tp.Any, cols: tuple[str, str] = ("Setting", "Value")) -> None:
    table = _imp("rich.table").Table(show_header=False, box=None, pad_edge=False)
    table.add_column(cols[0], style="bold cyan", min_width=22)
    table.add_column(cols[1], style="white", overflow="fold")
    for k, v in rows:
        table.add_row(k, v)
    _panel(con, table, title, border)


def _load_existing_profile(store: tp.Any, error_cls: type[RuntimeError]) -> tp.Any:
    try:
        return store.load()
    except FileNotFoundError as exc:
        raise error_cls("the native GCP runtime is not initialized; run `eyvan runtime init`") from exc
    except _imp(_PROF).GcpNativeRuntimeProfileError as exc:
        raise error_cls(f"the private native GCP runtime profile is invalid: {exc}") from exc


def _confirm(cmd: str, yes: bool, prompt: str, con: tp.Any, **kw: tp.Any) -> None:
    if yes:
        return
    if not (_attr("is_interactive")() if kw.get("interactive") is None else kw["interactive"]):
        raise click.ClickException(f"runtime {cmd} requires --yes outside a terminal")
    if (preview := kw.get("preview")) is not None:
        preview()
    if not _imp("rich.prompt").Confirm.ask(prompt, default=kw.get("default", False), console=con):
        raise click.Abort()


def _initialize_native_runtime(
    *, project_id: str, artifact_root_uri: str, profile_path: Path
) -> RuntimeInitializationResult:
    builder = native_worker_wheel_builder()
    try:
        store = _attr("GcpNativeRuntimeProfileStore")(profile_path)
        boot = _attr("GcpRuntimeBootstrap")(builder)
        return GcpRuntimeInitializer(store, boot).initialize(project_id=project_id, artifact_root_uri=artifact_root_uri)
    finally:
        builder.close()


def _restart_native_runtime(*, endpoint: tp.Any, profile_path: Path) -> RuntimeRestartResult:
    store = _attr("GcpNativeRuntimeProfileStore")(profile_path)
    profile = _load_existing_profile(store, GcpRuntimeRestartError)
    if profile.native_worker_wheel_uri is None:
        m = "the native GCP runtime has no staged Eyvan worker package; run `eyvan runtime init`"
        raise GcpRuntimeRestartError(m)
    cp_sup = _attr("LocalDaemonSupervisor")()
    cp = cp_sup.restart(endpoint, runtime_profile_path=store.path)
    try:
        agent = _attr("LocalAgentSupervisor")().restart(store.path, profile)
    except BaseException as agent_err:
        try:
            cp_sup.stop_started(cp, runtime_profile_path=store.path)
        except BaseException as clean_err:
            if isinstance(agent_err, Exception):
                if isinstance(clean_err, _imp(_DAEMON).LocalDaemonError):
                    m = "Eyvan could not restart its local GCP cell agent and could not stop the newly restarted "
                    raise GcpRuntimeRestartError(f"{m}control plane: {clean_err}") from agent_err
                raise
            m = "Eyvan could not stop the newly restarted control plane during runtime interruption "
            agent_err.add_note(f"{m}({type(clean_err).__name__}).")
        raise
    return RuntimeRestartResult(endpoint, cp, agent.endpoint, agent.state, replacement_trusted_callable_projects())


def _deploy_native_runtime(*, endpoint: tp.Any, profile_path: Path) -> RuntimeDeployResult:
    store = _attr("GcpNativeRuntimeProfileStore")(profile_path)
    profile = _load_existing_profile(store, GcpRuntimeDeployError)
    builder = native_worker_wheel_builder()
    try:
        staged = _attr("GcpRuntimeBootstrap")(builder).stage_native_worker_wheel(profile)
    except _imp(_BOOT).GcpRuntimeBootstrapError as exc:
        raise GcpRuntimeDeployError(f"could not stage the native worker wheel: {exc}") from exc
    finally:
        builder.close()
    if staged.native_worker_wheel_uri is None:
        raise GcpRuntimeDeployError("wheel staging completed without a worker wheel URI")
    store.save(staged)
    restart = _restart_native_runtime(endpoint=endpoint, profile_path=store.path)
    if stale := _attr("stale_components")(runtime_profile_path=store.path):
        m = "redeploy finished but these components still run older code than the source: "
        raise GcpRuntimeDeployError(m + ", ".join(stale))
    return RuntimeDeployResult(wheel_uri=staged.native_worker_wheel_uri, restart=restart, stale_after=stale)


def _stop_local_runtime(*, endpoint: tp.Any, profile_path: Path | None = None) -> RuntimeStopResult:
    dm = _imp(_DAEMON)
    sup = _attr("LocalDaemonSupervisor")()
    target = dm.LocalDaemonTarget.from_endpoint(endpoint)
    req_id = dm.runtime_profile_identifier(profile_path)
    stopped_pid: int | None = None
    rec = dm.read_owner_only_record(sup.paths.record_path(target)) if target else None
    rec_id: str | None = rec.runtime_profile_path if rec and rec.endpoint == endpoint else None
    if rec and rec.endpoint == endpoint and sup.process_liveness(rec.pid):
        if req_id is not None and rec_id not in {None, req_id}:
            m = f"the local Eyvan control plane at {endpoint.url} (pid {rec.pid}) belongs to "
            e = f"{m}native GCP runtime profile {rec_id}, not the selected {req_id}; refusing to stop it"
            raise dm.LocalDaemonConfigurationError(e)
        stopped_pid = rec.pid
    cp = sup.stop(endpoint)
    unsupervised = stopped_pid is None and sup.health_probe(endpoint)
    sel: str | None = req_id or rec_id
    dft_p = None if stopped_pid is not None else _attr("DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH")
    agent_profile: Path | None = Path(sel) if sel else dft_p
    a_sup = _attr("LocalAgentSupervisor")()
    a_ep = a_sup.endpoint
    a_pid = a_sup.stop(runtime_profile_path=agent_profile) if agent_profile is not None else None
    a_t = dm.LocalDaemonTarget.from_endpoint(a_ep) if a_pid is None else None
    a_rec = dm.read_owner_only_record(a_sup.paths.agent_record_path(a_t)) if a_t else None
    skipped = bool(a_rec and a_rec.endpoint == a_ep and a_rec.runtime_profile_path and a_sup.process_liveness(a_rec.pid))
    return RuntimeStopResult(endpoint, cp, stopped_pid, unsupervised, a_ep, a_pid, skipped)


def _profile_path(profile_path: Path | None) -> Path:
    return _attr("GcpNativeRuntimeProfileStore")(profile_path or _attr("DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH")).path


def _endpoint_and_profile(ctx: click.Context, profile_path: Path | None) -> tuple[tp.Any, Path]:
    em = _imp(_EP)
    root = ctx.find_root().obj
    url = root.base_url if isinstance(root, _imp(_ST).CliSession) else em.DEFAULT_CONTROL_PLANE_URL
    return em.ControlPlaneEndpoint.parse(url), _profile_path(profile_path)


@click.group("runtime")
def runtime_group() -> None:
    """Prepare the local native GCP runtime used by Eyvan fleets."""


@runtime_group.command("init")
@_o("--project", "project_id", help="GCP project ID. Defaults to autoscale defaults or active gcloud project.")
@_o(
    "--artifact-root",
    help="GCS bucket or prefix used for Eyvan artifacts and native worker staging. "
    "Defaults to gs://eyvan-<project>, which Eyvan creates when absent.",
)
@_PROFILE_OPT
@_o("--defaults", "defaults_path", type=_F, help="Read the project suggestion from this autoscale defaults YAML file.")
@_o("--cache-dir", type=_D, help="Override ~/.eyvan/autoscale.")
@_o("--yes", is_flag=True, help="Skip the interactive review confirmation.")
@json_option("Emit the non-secret initialized runtime summary as JSON.")
def initialize_runtime(**kw: tp.Any) -> None:
    """Create private local credentials and stage Eyvan's native GCP worker wheel."""
    o = SimpleNamespace(**kw)
    vproj = _imp("eyvan.capacity.autoscale").validate_gcp_project_id
    prof = _imp(_PROF)
    con = _attr("autoscale_console")(err=o.as_json)
    interactive = _attr("is_interactive")()
    if interactive:
        body = "Choose the GCP project and GCS root once. Eyvan creates local private credentials automatically."
        _panel(con, body, "[bold cyan]Eyvan Native GCP Runtime[/]", "cyan")

    def resolve(val: str | None, lbl: str, fn: tp.Any, el: str, exc_t: tp.Any, hint: str, dft: str | None = None) -> str:
        if val is not None:
            try:
                return fn(val)
            except exc_t as exc:
                raise click.ClickException(f"{el.lower()}: {exc}; {hint}") from exc
        if not interactive:
            if dft is not None:
                return dft
            msg = "could not resolve a GCP project; pass --project or run `eyvan autoscale init` in a terminal"
            raise click.ClickException(msg)
        while True:
            try:
                return fn(_imp("rich.prompt").Prompt.ask(lbl, default=dft, console=con).strip())
            except exc_t as exc:
                con.print(f"[bold red]{el}[/]: {exc}")

    sug = suggested_runtime_project
    pid = o.project_id if o.project_id is not None else sug(defaults_path=o.defaults_path, cache_dir=o.cache_dir)
    ph = "pass one you can see in `gcloud projects list` with --project"
    project_id = resolve(pid, "GCP project ID", vproj, "Invalid GCP project", ValueError, ph)
    norm = functools.partial(normalize_runtime_artifact_root, project_id)
    ah = "pass a bucket you own as --artifact-root gs://<bucket>/eyvan"
    pe = prof.GcpNativeRuntimeProfileError
    dft = prof.default_artifact_root_uri(project_id)
    artifact_root = resolve(o.artifact_root, "GCS artifact root", norm, "Invalid GCS artifact root", pe, ah, dft)
    resolved = _profile_path(o.profile_path)
    r_rows = [("GCP project", project_id), ("GCS artifact root", artifact_root), ("Private profile", str(resolved))]
    prev = functools.partial(_render_kv, con, "[bold cyan]Review native GCP runtime[/]", "cyan", r_rows)
    _confirm("init", o.yes, "Initialize this runtime", con, default=True, interactive=interactive, preview=prev)
    errs = (pe, _imp(_BOOT).GcpRuntimeBootstrapError, _WERR, GcpRuntimeInitializationError)
    try:
        res = _initialize_native_runtime(project_id=project_id, artifact_root_uri=artifact_root, profile_path=resolved)
    except errs as exc:
        raise click.ClickException(f"could not initialize native GCP runtime: {exc}") from exc
    if o.as_json:
        return emit_json(res.as_document())
    uri = str(res.as_document()["native_worker_wheel_uri"])
    rows = [("GCP project", res.profile.project_id), ("GCS artifact root", res.profile.artifact_root_uri)]
    rows += [("Native worker package", uri), ("Private profile", str(res.profile_path))]
    _render_kv(con, "[bold green]Native GCP runtime ready[/]", "green", rows)


def _lifecycle(name: str, doc: str, errs: tuple[type[Exception], ...], **cfg: str) -> click.Command:
    def _cb(context: click.Context, profile_path: Path | None, yes: bool, as_json: bool) -> None:
        con = _attr("autoscale_console")(err=as_json)
        (ep, resolved) = _endpoint_and_profile(context, profile_path)
        rows = [("Control plane", ep.url), ("Private profile", str(resolved))]
        prev = functools.partial(_render_kv, con, cfg["review"], "yellow", rows) if "review" in cfg else None
        _confirm(name, yes, cfg["prompt"], con, preview=prev)
        try:
            res = _attr(f"_{name}_native_runtime")(endpoint=ep, profile_path=resolved)
        except (*errs, _imp(_DAEMON).LocalDaemonError) as exc:
            raise click.ClickException(f"{cfg['err']}: {exc}") from exc
        if as_json:
            return emit_json(res.as_document())
        rst = res if isinstance(res, RuntimeRestartResult) else res.restart
        srows = [("Control plane", rst.control_plane.state.value), ("Cell agent", rst.agent_state.value)]
        if rst.trusted_callable_projects:
            srows.append(("Trusted callables", ", ".join(rst.trusted_callable_projects)))
        _render_kv(con, "[bold green]Native GCP runtime restarted[/]", "green", srows, ("Service", "State"))
        if (warn := rst.callable_trust_warning) is not None:
            _panel(con, warn, "[bold yellow]Callable trust narrowed[/]", "yellow")
        if "note" in cfg:
            con.print(cfg["note"])

    _cb.__doc__ = doc
    yh = cfg["yh"]
    jh = f"Emit the non-secret {name} summary as JSON."
    popt = _PROFILE_OPT if name == "restart" else _o("--profile", "profile_path", type=_F)
    w: tp.Any = popt(_o("--yes", is_flag=True, help=yh)(json_option(jh)(click.pass_context(_cb))))
    return runtime_group.command(name)(w)


restart_runtime = _lifecycle(
    "restart",
    "Replace the locally supervised API with the selected native GCP runtime profile.",
    (GcpRuntimeRestartError,),
    yh="Confirm replacement of a verified local Eyvan control plane.",
    prompt="Restart this local runtime",
    err="could not restart native GCP runtime",
    review="[bold yellow]Restart native GCP runtime[/]",
)
deploy_runtime = _lifecycle(
    "deploy",
    "Rebuild and redeploy every local component from the current source.\n\n"
    "Stages the worker wheel and restarts the control plane and cell agent as one\n"
    "step, then verifies that nothing is left running older code.",
    (GcpRuntimeDeployError, GcpRuntimeRestartError),
    yh="Confirm redeploying every local Eyvan component.",
    prompt="Redeploy every local Eyvan component",
    err="could not redeploy the native GCP runtime",
    note="[green]every local component now runs the current source[/]",
)


@runtime_group.command("stop")
@_PROFILE_OPT
@json_option("Emit the stop result as JSON.")
@click.pass_context
def stop_runtime(context: click.Context, profile_path: Path | None, as_json: bool) -> None:
    """Stop the locally supervised Eyvan control plane and cell agent."""
    con = _attr("autoscale_console")(err=as_json)
    (ep, _) = _endpoint_and_profile(context, profile_path)
    try:
        res = _stop_local_runtime(endpoint=ep, profile_path=profile_path)
    except (_imp(_SUP).GcpRuntimeError, _imp(_DAEMON).LocalDaemonError) as exc:
        what = "cell agent" if isinstance(exc, _imp(_SUP).GcpRuntimeError) else "control plane"
        raise click.ClickException(f"could not stop local {what}: {exc}") from exc
    if as_json:
        return emit_json(res.as_document())

    def _say(ok: bool, pid: int | None, alt: bool, what: str, u: str, warn: str) -> None:
        if ok:
            con.print(f"[green]Stopped supervised {what} at {u} (pid {pid}).[/]")
        else:
            con.print(f"[yellow]{warn}[/]" if alt else f"[dim]No supervised {what} is running at {u}.[/]")

    u = res.endpoint.url
    au = res.agent_endpoint.url
    un = f"No supervised control plane is recorded for {u}, "
    un += "but an unsupervised control plane is answering there and was left running."
    sk = f"Supervised cell agent at {au} belongs to a different runtime profile "
    sk += "and was left running; pass --profile to stop it."
    _say(res.control_plane_stopped, res.stopped_pid, res.running_unsupervised, "control plane", u, un)
    _say(res.agent_stopped, res.agent_stopped_pid, res.agent_skipped_other_profile, "cell agent", au, sk)


def register_runtime_commands(group: click.Group) -> None:
    """Attach native GCP runtime setup commands to the root CLI."""
    group.add_command(runtime_group)


__all__ = (
    "GcpRuntimeDeployError",
    "GcpRuntimeInitializationError",
    "GcpRuntimeInitializer",
    "GcpRuntimeRestartError",
    "InstalledDistributionWheelBuilder",
    "NativeWorkerWheelBuildError",
    "NativeWorkerWheelSource",
    "RuntimeDeployResult",
    "RuntimeInitializationResult",
    "RuntimeRestartResult",
    "RuntimeStopResult",
    "UvNativeWorkerWheelBuilder",
    "initialize_runtime",
    "installed_eyvan_distribution",
    "native_worker_wheel_builder",
    "normalize_runtime_artifact_root",
    "register_runtime_commands",
    "restart_runtime",
    "runtime_group",
    "stop_runtime",
    "suggested_runtime_project",
)
