# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Private local supervision for Eyvan's native GCP API-and-agent runtime."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
import typing as tp
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from pydantic import ValidationError

from eyvan._internal.build_identity import build_identity
from eyvan._internal.compat import StrEnum
from eyvan._internal.process_stop import single_option_value as _single_option_value
from eyvan._internal.process_stop import stop_recorded_managed_process
from eyvan.capacity.providers.gcp.runtime.profile import (
    DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH,
    GcpNativeRuntimeProfile,
    GcpNativeRuntimeProfileError,
    GcpNativeRuntimeProfileStore,
)
from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.server.local.daemon import (
    DEFAULT_LOCAL_CELL_AGENT_URL,
    Clock,
    LocalDaemonConfigurationError,
    LocalDaemonError,
    LocalDaemonPaths,
    LocalDaemonProcess,
    LocalDaemonRecord,
    LocalDaemonResult,
    LocalDaemonState,
    LocalDaemonSupervisor,
    LocalDaemonTarget,
    ProcessKiller,
    Sleeper,
    clear_owner_only_record,
    force_kill_process,
    open_owner_only_log,
    owner_only_startup_lock,
    process_is_alive,
    read_owner_only_record,
    runtime_profile_identifier,
    serving_runtime_profile_path,
    serving_source_digest,
    stop_owned_process,
    write_owner_only_record,
)
from eyvan.worker.agent.client import CellAgentClient, CellAgentUnavailableError
from eyvan.worker.agent.models import AgentBuild, AgentCapabilities

if tp.TYPE_CHECKING:
    from eyvan.capacity.fleet_config import EyvanFleetConfig

DEFAULT_LOCAL_GCP_AGENT_URL = DEFAULT_LOCAL_CELL_AGENT_URL
_NATIVE_GCP_BACKENDS = frozenset({"gcp", "gcp-compute", "gcp-tpu", "gcp-attach", "compute", "tpu"})


class GcpRuntimeError(LocalDaemonError): ...


class GcpRuntimeProfileNotPreparedError(GcpRuntimeError): ...


class LocalAgentConfigurationError(GcpRuntimeError): ...


class LocalAgentStartupError(GcpRuntimeError):
    def __init__(self, endpoint: ControlPlaneEndpoint, log_path: Path, reason: str) -> None:
        self.endpoint = endpoint
        self.log_path = log_path
        self.reason = reason
        super().__init__(f"Eyvan could not start its local GCP cell agent at {endpoint.url}: {reason}. See {log_path}.")


class LocalAgentState(StrEnum):
    REUSED = "reused"
    STARTED = "started"


@dataclass(frozen=True, slots=True)
class LocalAgentCommand:
    target: LocalDaemonTarget
    log_path: Path
    runtime_profile_path: Path

    @property
    def argv(self) -> tuple[str, ...]:
        return (
            sys.executable,
            "-m",
            "eyvan.worker.agent.cli",
            "--host",
            self.target.host,
            "--port",
            str(self.target.port),
            "--runtime-profile",
            str(self.runtime_profile_path),
            "--log-level",
            "info",
        )


class LocalAgentLauncher(tp.Protocol):
    def start(self, command: LocalAgentCommand) -> LocalDaemonProcess: ...


class LocalControlPlaneSupervisor(tp.Protocol):
    def ensure(
        self, endpoint: str | ControlPlaneEndpoint, *, runtime_profile_path: Path | None = None
    ) -> LocalDaemonResult: ...
    def stop_started(self, result: LocalDaemonResult, *, runtime_profile_path: Path) -> None: ...


AgentCapabilitiesProbe: tp.TypeAlias = tp.Callable[[ControlPlaneEndpoint, str], AgentCapabilities | None]
ProcessArgumentReader: tp.TypeAlias = tp.Callable[[int], tuple[str, ...] | None]
ProcessLiveness: tp.TypeAlias = tp.Callable[[int], bool]
ProcessTerminator: tp.TypeAlias = tp.Callable[[int], None]


@dataclass(frozen=True, slots=True)
class LocalAgentResult:
    endpoint: ControlPlaneEndpoint
    state: LocalAgentState
    pid: int
    log_path: Path
    capabilities: AgentCapabilities


class NativeGcpCellAgentSupervisor(tp.Protocol):
    def ensure(
        self, profile_path: Path, profile: GcpNativeRuntimeProfile, *, reference_digest: str | None = None
    ) -> LocalAgentResult: ...


class NativeGcpRuntimePreparer(tp.Protocol):
    def ensure(self, endpoint: str | ControlPlaneEndpoint) -> GcpRuntimeResult: ...


@dataclass(frozen=True, slots=True)
class SubprocessLocalAgentLauncher:
    def start(self, command: LocalAgentCommand) -> LocalDaemonProcess:
        with open_owner_only_log(command.log_path) as log:
            return subprocess.Popen(
                command.argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )


def _probe_agent(endpoint: ControlPlaneEndpoint, secret: str, timeout_s: float, method: str) -> tp.Any:
    try:
        with httpx.Client(
            base_url=endpoint.url, headers={"Authorization": f"Bearer {secret}"}, timeout=timeout_s, trust_env=False
        ) as transport:
            return getattr(CellAgentClient(endpoint.url, client=transport), method)()
    except (CellAgentUnavailableError, httpx.HTTPError, ValidationError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class HttpCellAgentCapabilitiesProbe:
    timeout_s: float = 0.25

    def __call__(self, endpoint: ControlPlaneEndpoint, secret: str) -> AgentCapabilities | None:
        return tp.cast(AgentCapabilities | None, _probe_agent(endpoint, secret, self.timeout_s, "capabilities"))


@dataclass(frozen=True, slots=True)
class HttpCellAgentBuildProbe:
    timeout_s: float = 0.5

    def __call__(self, endpoint: ControlPlaneEndpoint, secret: str) -> AgentBuild | None:
        return tp.cast(AgentBuild | None, _probe_agent(endpoint, secret, self.timeout_s, "build"))


def _read_local_agent_process_arguments(pid: int) -> tuple[str, ...] | None:
    try:
        res = subprocess.run(
            ("ps", "-ww", "-p", str(pid), "-o", "command="), check=False, capture_output=True, text=True
        )
        cmd = res.stdout.strip()
        return tuple(shlex.split(cmd)) if res.returncode == 0 and cmd else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _terminate_local_agent_process(pid: int) -> None:
    os.kill(pid, signal.SIGTERM)


def _matches_local_agent_process(
    arguments: tuple[str, ...] | None, target: LocalDaemonTarget, *, runtime_profile_path: str
) -> bool:
    return (
        arguments is not None
        and any(arguments[i : i + 2] == ("-m", "eyvan.worker.agent.cli") for i in range(len(arguments) - 1))
        and _single_option_value(arguments, "--host") == target.host
        and _single_option_value(arguments, "--port") == str(target.port)
        and _single_option_value(arguments, "--runtime-profile") == runtime_profile_path
    )


@dataclass(frozen=True, slots=True)
class LocalAgentSupervisor:
    """Start or reuse one authenticated local GCP cell agent for one private profile."""

    paths: LocalDaemonPaths = field(default_factory=LocalDaemonPaths)
    launcher: LocalAgentLauncher = field(default_factory=SubprocessLocalAgentLauncher)
    capability_probe: AgentCapabilitiesProbe = field(default_factory=HttpCellAgentCapabilitiesProbe)
    build_probe: tp.Callable[[ControlPlaneEndpoint, str], AgentBuild | None] = field(
        default_factory=HttpCellAgentBuildProbe
    )
    endpoint: ControlPlaneEndpoint = field(
        default_factory=lambda: ControlPlaneEndpoint.parse(DEFAULT_LOCAL_GCP_AGENT_URL)
    )
    startup_timeout_s: float = 20.0
    poll_interval_s: float = 0.1
    clock: Clock = field(default_factory=lambda: time.monotonic)
    sleeper: Sleeper = field(default_factory=lambda: time.sleep)
    process_argument_reader: ProcessArgumentReader = _read_local_agent_process_arguments
    process_liveness: ProcessLiveness = process_is_alive
    process_terminator: ProcessTerminator = _terminate_local_agent_process
    process_killer: ProcessKiller = force_kill_process

    def __post_init__(self) -> None:
        if self.startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be positive")
        if self.poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        if LocalDaemonTarget.from_endpoint(self.endpoint) is None:
            raise ValueError("local GCP cell agent endpoint must be literal HTTP loopback")

    def _target(self) -> LocalDaemonTarget:
        target = LocalDaemonTarget.from_endpoint(self.endpoint)
        assert target is not None
        return target

    def _paths_for(self) -> tuple[LocalDaemonTarget, Path, Path, Path]:
        t = self._target()
        return t, self.paths.agent_record_path(t), self.paths.agent_log_path(t), self.paths.agent_lock_path(t)

    @staticmethod
    def _prepared_profile(profile_path: Path, profile: GcpNativeRuntimeProfile) -> tuple[Path, str]:
        if profile.native_worker_wheel_uri is None:
            raise GcpRuntimeProfileNotPreparedError(
                "the native GCP runtime has no staged Eyvan worker package; run `eyvan runtime init`"
            )
        expanded = profile_path.expanduser().resolve()
        return expanded, str(expanded)

    def ensure(
        self, profile_path: Path, profile: GcpNativeRuntimeProfile, *, reference_digest: str | None = None
    ) -> LocalAgentResult:
        expanded, profile_id = self._prepared_profile(profile_path, profile)
        target, rec_path, log_path, lock_path = self._paths_for()
        with owner_only_startup_lock(lock_path):
            for _ in range(2):
                self._replace_stale_code(profile, profile_id, rec_path, log_path, target, reference_digest)
                if (
                    existing := self._existing_result(profile, profile_id, rec_path, log_path, reference_digest)
                ) is not None:
                    return existing
            return self._start_locked(target, expanded, profile, profile_id, rec_path, log_path, reference_digest)

    def _stop_and_clear(
        self, record: LocalDaemonRecord, target: LocalDaemonTarget, log_path: Path, rec_path: Path, profile_id: str
    ) -> None:
        self._stop_recorded_agent(record, target=target, log_path=log_path, expected_runtime_profile_path=profile_id)
        clear_owner_only_record(rec_path, pid=record.pid)

    def _is_live_owned(self, record: LocalDaemonRecord | None, profile_id: str) -> bool:
        return (
            record is not None
            and record.endpoint == self.endpoint
            and self.process_liveness(record.pid)
            and record.runtime_profile_path == profile_id
        )

    def restart(self, profile_path: Path, profile: GcpNativeRuntimeProfile) -> LocalAgentResult:
        expanded, profile_id = self._prepared_profile(profile_path, profile)
        target, rec_path, log_path, lock_path = self._paths_for()
        with owner_only_startup_lock(lock_path):
            record = read_owner_only_record(rec_path)
            if record is not None and record.endpoint != self.endpoint:
                raise LocalAgentConfigurationError(
                    f"the recorded Eyvan cell-agent endpoint does not match {self.endpoint.url}; refusing to stop it"
                )
            if record is not None and self.process_liveness(record.pid):
                if record.runtime_profile_path != profile_id:
                    raise LocalAgentConfigurationError(
                        f"the local Eyvan cell agent at {self.endpoint.url} belongs to a different runtime profile; "
                        "refusing to stop it"
                    )
                self._stop_and_clear(record, target, log_path, rec_path, profile_id)
            else:
                if (caps := self.capability_probe(self.endpoint, profile.agent_shared_secret)) is not None:
                    self._validate_capabilities(caps)
                    reason = (
                        "it is not owned by the selected native GCP runtime profile"
                        if record is None
                        else "its owner-only PID record is stale"
                    )
                    raise LocalAgentConfigurationError(
                        f"a cell agent is already listening at {self.endpoint.url}, but {reason}; refusing to stop it"
                    )
                if record is not None:
                    clear_owner_only_record(rec_path, pid=record.pid)
            return self._start_locked(target, expanded, profile, profile_id, rec_path, log_path, None)

    def stop(self, *, runtime_profile_path: Path | None = None) -> int | None:
        target, rec_path, log_path, lock_path = self._paths_for()
        expected_id = runtime_profile_identifier(runtime_profile_path)
        with owner_only_startup_lock(lock_path):
            if (record := read_owner_only_record(rec_path)) is None:
                return None
            if record.endpoint != self.endpoint:
                raise LocalAgentConfigurationError(
                    f"the recorded Eyvan cell-agent endpoint does not match {self.endpoint.url}; refusing to stop it"
                )
            if expected_id is not None and record.runtime_profile_path != expected_id:
                return None
            if self.process_liveness(record.pid):
                if record.runtime_profile_path is None:
                    raise LocalAgentConfigurationError(
                        f"the recorded Eyvan cell agent at {self.endpoint.url} names no runtime profile; "
                        "refusing to stop it"
                    )
                self._stop_and_clear(record, target, log_path, rec_path, record.runtime_profile_path)
                return record.pid
            clear_owner_only_record(rec_path, pid=record.pid)
            return None

    def _start_locked(
        self,
        target: LocalDaemonTarget,
        expanded: Path,
        profile: GcpNativeRuntimeProfile,
        profile_id: str,
        rec_path: Path,
        log_path: Path,
        reference_digest: str | None,
    ) -> LocalAgentResult:
        caller = build_identity().source_digest
        if reference_digest is not None and caller is not None and reference_digest != caller:
            raise LocalAgentConfigurationError(
                "the serving control plane and this process run different builds; "
                "run 'eyvan runtime deploy --yes' to replace them together"
            )
        try:
            proc = self.launcher.start(LocalAgentCommand(target, log_path, expanded))
        except OSError as exc:
            raise LocalAgentStartupError(self.endpoint, log_path, str(exc)) from exc
        try:
            write_owner_only_record(rec_path, LocalDaemonRecord(self.endpoint, proc.pid, profile_id))

            def check_alive() -> None:
                if (rc := proc.poll()) is not None:
                    clear_owner_only_record(rec_path, pid=proc.pid)
                    raise LocalAgentStartupError(self.endpoint, log_path, f"agent process exited with status {rc}")

            caps = self._poll_until_ready(
                profile, log_path, check_alive=check_alive, timeout_reason="agent did not become ready before timeout"
            )
            if self._agent_digest_skew(profile, reference_digest) is not None:
                raise LocalAgentConfigurationError(
                    "the started cell agent runs a different build from the runtime; "
                    "run 'eyvan runtime deploy --yes' to replace them together"
                )
            return LocalAgentResult(self.endpoint, LocalAgentState.STARTED, proc.pid, log_path, caps)
        except BaseException as err:
            try:
                stop_owned_process(proc)
                if proc.poll() is None:
                    err.add_note(
                        f"new cell-agent PID {proc.pid} did not exit after startup cleanup; "
                        f"any ownership record was retained. See {log_path}."
                    )
                else:
                    clear_owner_only_record(rec_path, pid=proc.pid)
            except BaseException as cleanup_err:
                err.add_note(
                    f"startup cleanup for new cell-agent PID {proc.pid} failed ({type(cleanup_err).__name__}); "
                    f"any ownership record was retained. See {log_path}."
                )
            raise

    def _agent_digest_skew(
        self, profile: GcpNativeRuntimeProfile, reference_digest: str | None
    ) -> tuple[str, str] | None:
        remote = self.build_probe(self.endpoint, profile.agent_shared_secret) if self.build_probe is not None else None
        if remote is None or remote.source_digest is None:
            return None
        ref = reference_digest or build_identity().source_digest
        return (remote.source_digest, ref) if ref is not None and ref != remote.source_digest else None

    def _replace_stale_code(
        self,
        profile: GcpNativeRuntimeProfile,
        profile_id: str,
        rec_path: Path,
        log_path: Path,
        target: LocalDaemonTarget,
        reference_digest: str | None,
    ) -> None:
        if (skew := self._agent_digest_skew(profile, reference_digest)) is None:
            return
        record = read_owner_only_record(rec_path)
        if not self._is_live_owned(record, profile_id):
            raise LocalAgentConfigurationError(
                f"a cell agent built from different code is listening at {self.endpoint.url} "
                f"(running digest {skew[0][:12]}, this process {skew[1][:12]}); "
                "it is not owned by the selected runtime profile, so it was not replaced automatically -- "
                "run 'eyvan runtime restart --yes' to replace it explicitly"
            )
        assert record is not None
        self._stop_and_clear(record, target, log_path, rec_path, profile_id)

    def _existing_result(
        self,
        profile: GcpNativeRuntimeProfile,
        profile_id: str,
        rec_path: Path,
        log_path: Path,
        reference_digest: str | None,
    ) -> LocalAgentResult | None:
        caps = self.capability_probe(self.endpoint, profile.agent_shared_secret)
        record = read_owner_only_record(rec_path)
        if caps is None:
            if not (record is not None and record.endpoint == self.endpoint and self.process_liveness(record.pid)):
                return None
            if record.runtime_profile_path != profile_id:
                raise LocalAgentConfigurationError(
                    f"the local Eyvan cell agent at {self.endpoint.url} is running with a different runtime profile"
                )

            def check_alive() -> None:
                if not self.process_liveness(record.pid):
                    clear_owner_only_record(rec_path, pid=record.pid)
                    raise LocalAgentStartupError(
                        self.endpoint, log_path, "recorded agent process exited before readiness"
                    )

            caps = self._poll_until_ready(
                profile,
                log_path,
                check_alive=check_alive,
                timeout_reason="recorded agent did not become ready before timeout",
            )
        else:
            self._validate_capabilities(caps)
            if record is None or record.endpoint != self.endpoint or not self.process_liveness(record.pid):
                raise LocalAgentConfigurationError(
                    f"a cell agent is already listening at {self.endpoint.url}, but it is not owned by the selected "
                    "native GCP runtime profile"
                )
            if record.runtime_profile_path != profile_id:
                raise LocalAgentConfigurationError(
                    f"the local Eyvan cell agent at {self.endpoint.url} is running with a different runtime profile"
                )
        if self._agent_digest_skew(profile, reference_digest) is not None:
            self._replace_stale_code(profile, profile_id, rec_path, log_path, self._target(), reference_digest)
            return None
        return LocalAgentResult(self.endpoint, LocalAgentState.REUSED, record.pid, log_path, caps)

    def _poll_until_ready(
        self,
        profile: GcpNativeRuntimeProfile,
        log_path: Path,
        *,
        check_alive: tp.Callable[[], None],
        timeout_reason: str,
    ) -> AgentCapabilities:
        deadline = self.clock() + self.startup_timeout_s
        while True:
            if (caps := self.capability_probe(self.endpoint, profile.agent_shared_secret)) is not None:
                self._validate_capabilities(caps)
                return caps
            check_alive()
            if (remaining := deadline - self.clock()) <= 0:
                raise LocalAgentStartupError(self.endpoint, log_path, timeout_reason)
            self.sleeper(min(self.poll_interval_s, remaining))

    def _stop_recorded_agent(
        self, record: LocalDaemonRecord, *, target: LocalDaemonTarget, log_path: Path, expected_runtime_profile_path: str
    ) -> None:
        stop_recorded_managed_process(
            record.pid,
            endpoint_url=target.endpoint.url,
            log_path=log_path,
            process_label="Eyvan cell-agent",
            error_type=LocalAgentConfigurationError,
            process_liveness=self.process_liveness,
            process_verifier=lambda pid: _matches_local_agent_process(
                self.process_argument_reader(pid), target, runtime_profile_path=expected_runtime_profile_path
            ),
            process_terminator=self.process_terminator,
            process_killer=self.process_killer,
            graceful_timeout_s=min(self.startup_timeout_s, 10.0),
            forced_timeout_s=min(self.startup_timeout_s, 5.0),
            poll_interval_s=self.poll_interval_s,
            clock=self.clock,
            sleeper=self.sleeper,
        )

    @staticmethod
    def _validate_capabilities(capabilities: AgentCapabilities) -> None:
        if capabilities.provider != "gcp" or capabilities.executor != "eyvan-native":
            raise LocalAgentConfigurationError(
                "the local Eyvan cell agent must expose provider 'gcp' and executor 'eyvan-native' for native GCP runs"
            )


@dataclass(frozen=True, slots=True)
class GcpRuntimeResult:
    profile: GcpNativeRuntimeProfile
    control_plane: LocalDaemonResult
    agent: LocalAgentResult


@dataclass(frozen=True, slots=True)
class GcpNativeRuntimeSupervisor:
    profile_store: GcpNativeRuntimeProfileStore = field(default_factory=GcpNativeRuntimeProfileStore)
    control_plane: LocalControlPlaneSupervisor = field(default_factory=LocalDaemonSupervisor)
    agent: NativeGcpCellAgentSupervisor = field(default_factory=LocalAgentSupervisor)

    @classmethod
    def for_endpoint(cls, endpoint: str | ControlPlaneEndpoint) -> GcpNativeRuntimeSupervisor:
        return cls(profile_store=GcpNativeRuntimeProfileStore(runtime_profile_path_for(endpoint)))

    def ensure(self, endpoint: str | ControlPlaneEndpoint) -> GcpRuntimeResult:
        configured = ControlPlaneEndpoint.parse(endpoint)
        if LocalDaemonTarget.from_endpoint(configured) is None:
            raise GcpRuntimeError(
                "the native GCP runtime requires a literal HTTP loopback control-plane URL such as http://127.0.0.1:8080"
            )
        try:
            profile = self.profile_store.load()
        except FileNotFoundError as exc:
            raise GcpRuntimeProfileNotPreparedError(
                "the native GCP runtime is not initialized; run `eyvan runtime init`"
            ) from exc
        except GcpNativeRuntimeProfileError as exc:
            raise GcpRuntimeError(f"the private native GCP runtime profile is invalid: {exc}") from exc
        if profile.native_worker_wheel_uri is None:
            raise GcpRuntimeProfileNotPreparedError(
                "the native GCP runtime has no staged Eyvan worker package; run `eyvan runtime init`"
            )
        try:
            control_plane = self.control_plane.ensure(configured, runtime_profile_path=self.profile_store.path)
        except LocalDaemonConfigurationError as exc:
            raise GcpRuntimeError(
                f"{exc}. Restart the locally supervised Eyvan control plane, then retry the native GCP command"
            ) from exc
        try:
            serving = serving_source_digest(configured)
            caller = build_identity().source_digest
            if serving is not None and caller is not None and serving != caller:
                warnings.warn(
                    f"this Eyvan ({caller[:12]}) differs from the local runtime it is using ({serving[:12]}); "
                    "run 'eyvan runtime deploy --yes' to move the control plane, cell agent and worker package "
                    "to it together",
                    RuntimeWarning,
                    stacklevel=2,
                )
            agent = self.agent.ensure(self.profile_store.path, profile, reference_digest=serving)
        except BaseException as agent_err:
            if control_plane.state is LocalDaemonState.STARTED:
                try:
                    self.control_plane.stop_started(control_plane, runtime_profile_path=self.profile_store.path)
                except BaseException as cleanup_err:
                    if isinstance(agent_err, Exception) and isinstance(cleanup_err, LocalDaemonError):
                        raise GcpRuntimeError(
                            "Eyvan could not start its local GCP cell agent and could not stop the newly started "
                            f"control plane: {cleanup_err}"
                        ) from agent_err
                    agent_err.add_note(
                        "Eyvan could not stop the newly started control plane during agent startup rollback: "
                        f"{type(cleanup_err).__name__}: {cleanup_err}"
                    )
            raise
        return GcpRuntimeResult(profile=profile, control_plane=control_plane, agent=agent)


def ensure_gcp_native_runtime(
    endpoint: str | ControlPlaneEndpoint, *, profile_path: Path | None = None
) -> GcpRuntimeResult:
    sup = (
        GcpNativeRuntimeSupervisor.for_endpoint(endpoint)
        if profile_path is None
        else GcpNativeRuntimeSupervisor(profile_store=GcpNativeRuntimeProfileStore(profile_path))
    )
    return sup.ensure(endpoint)


def runtime_profile_path_for(endpoint: str | ControlPlaneEndpoint | None) -> Path:
    if endpoint is not None:
        try:
            if (serving := serving_runtime_profile_path(endpoint)) is not None:
                return serving
        except ValueError:
            pass
    return DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH


def has_gcp_native_runtime_profile(endpoint: str | ControlPlaneEndpoint | None = None) -> bool:
    try:
        GcpNativeRuntimeProfileStore(runtime_profile_path_for(endpoint)).load()
    except FileNotFoundError:
        return False
    except GcpNativeRuntimeProfileError as exc:
        raise GcpRuntimeError(f"the private native GCP runtime profile is invalid: {exc}") from exc
    return True


def requires_native_gcp_runtime(config: EyvanFleetConfig) -> bool:
    if config.provider.type != "gcp":
        return False
    from eyvan.capacity.drivers.base import canonical_execution_backend

    return any(
        nt.agent_endpoint is None
        and config.agent_endpoint is None
        and canonical_execution_backend(nt.executor or config.executor) == "eyvan-native"
        and (nt.capacity_backend or nt.default_capacity_backend).strip().lower().replace("_", "-")
        in _NATIVE_GCP_BACKENDS
        for nt in config.pools.values()
    )


__all__ = (
    "DEFAULT_LOCAL_GCP_AGENT_URL",
    "AgentCapabilitiesProbe",
    "GcpNativeRuntimeSupervisor",
    "GcpRuntimeError",
    "GcpRuntimeProfileNotPreparedError",
    "GcpRuntimeResult",
    "HttpCellAgentBuildProbe",
    "HttpCellAgentCapabilitiesProbe",
    "LocalAgentCommand",
    "LocalAgentConfigurationError",
    "LocalAgentLauncher",
    "LocalAgentResult",
    "LocalAgentStartupError",
    "LocalAgentState",
    "LocalAgentSupervisor",
    "LocalControlPlaneSupervisor",
    "NativeGcpCellAgentSupervisor",
    "NativeGcpRuntimePreparer",
    "SubprocessLocalAgentLauncher",
    "ensure_gcp_native_runtime",
    "has_gcp_native_runtime_profile",
    "requires_native_gcp_runtime",
    "runtime_profile_path_for",
)
