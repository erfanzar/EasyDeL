# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Local-only supervision for Eyvan's zero-configuration control plane."""

from __future__ import annotations

import fcntl
import hashlib
import ipaddress
import json
import os
import signal
import stat
import subprocess
import sys
import time
import typing as tp
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partialmethod
from pathlib import Path
from urllib.parse import urlsplit

from eyvan._internal import process_stop as _ps
from eyvan._internal.compat import StrEnum
from eyvan._internal.workspace import create_private_directory
from eyvan.server.local.profile import DEFAULT_LOCAL_CONTROL_PLANE_PATH, owner_only_store

if tp.TYPE_CHECKING:
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

Clock, Sleeper, ProcessKiller = _ps.Clock, _ps.Sleeper, _ps.ProcessKiller
VerifiedProcessStopOutcome, stop_verified_process = _ps.VerifiedProcessStopOutcome, _ps.stop_verified_process
_single_option_value = _ps.single_option_value

_DEFAULT_CONTROL_PLANE_URL = "http://127.0.0.1:8080"
DEFAULT_LOCAL_DAEMON_DIRECTORY = DEFAULT_LOCAL_CONTROL_PLANE_PATH.parent
DEFAULT_LOCAL_MANAGED_ARTIFACTS_PATH = DEFAULT_LOCAL_DAEMON_DIRECTORY / "managed-artifacts"
DEFAULT_LOCAL_CELL_AGENT_URL = "http://127.0.0.1:8090"


def _parse_endpoint(value: str | ControlPlaneEndpoint) -> ControlPlaneEndpoint:
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

    return ControlPlaneEndpoint.parse(value)


class LocalDaemonError(RuntimeError):
    """Base error for local Eyvan control-plane supervision."""


class LocalDaemonStateError(LocalDaemonError):
    """A local daemon metadata or log path is unsafe to use."""


class LocalDaemonConfigurationError(LocalDaemonError):
    """A live owned daemon does not match the requested local runtime configuration."""


class LocalDaemonStartupError(LocalDaemonError):
    """Eyvan could not start a usable local control-plane process."""

    def __init__(self, endpoint: ControlPlaneEndpoint, log_path: Path, reason: str) -> None:
        self.endpoint, self.log_path, self.reason = endpoint, log_path, reason
        super().__init__(f"Eyvan could not start its local control plane at {endpoint.url}: {reason}. See {log_path}.")


class LocalDaemonState(StrEnum):
    SKIPPED = "skipped"
    REUSED = "reused"
    STARTED = "started"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class LocalDaemonTarget:
    endpoint: ControlPlaneEndpoint
    host: str
    port: int

    @classmethod
    def from_endpoint(cls, endpoint: ControlPlaneEndpoint) -> LocalDaemonTarget | None:
        parsed = urlsplit(endpoint.url)
        if parsed.scheme != "http" or parsed.path or parsed.hostname is None:
            return None
        try:
            addr = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            return None
        port = 80 if parsed.port is None else parsed.port
        return cls(endpoint, addr.compressed, port) if addr.is_loopback and 1 <= port <= 65535 else None


@dataclass(frozen=True, slots=True)
class LocalDaemonProfile:
    endpoint: ControlPlaneEndpoint
    state_path: Path
    artifact_token_key_path: Path
    artifact_store_path: Path

    @classmethod
    def for_target(cls, target: LocalDaemonTarget, *, profile_directory: Path) -> LocalDaemonProfile:
        root = DEFAULT_LOCAL_DAEMON_DIRECTORY if target.endpoint.url == _DEFAULT_CONTROL_PLANE_URL else profile_directory
        return cls(target.endpoint, root / "control-plane.json", root / "artifact-token.key", root / "managed-artifacts")

    @property
    def artifact_store_uri(self) -> str:
        return str(self.artifact_store_path)


@dataclass(frozen=True, slots=True)
class LocalDaemonPaths:
    directory: Path = DEFAULT_LOCAL_DAEMON_DIRECTORY

    @property
    def resolved_directory(self) -> Path:
        return self.directory.expanduser()

    @staticmethod
    def _identifier(target: LocalDaemonTarget) -> str:
        return f"{target.port}-{hashlib.sha256(target.endpoint.url.encode('utf-8')).hexdigest()[:16]}"

    def _named(self, prefix: str, suffix: str, target: LocalDaemonTarget) -> Path:
        return self.resolved_directory / f"{prefix}-{self._identifier(target)}.{suffix}"

    record_path = partialmethod(_named, "control-plane", "pid")
    log_path = partialmethod(_named, "control-plane", "log")
    lock_path = partialmethod(_named, "control-plane", "lock")
    agent_record_path = partialmethod(_named, "cell-agent", "pid")
    agent_log_path = partialmethod(_named, "cell-agent", "log")
    agent_lock_path = partialmethod(_named, "cell-agent", "lock")

    def profile_directory(self, target: LocalDaemonTarget) -> Path:
        return self.resolved_directory / "profiles" / self._identifier(target)

    def profile(self, target: LocalDaemonTarget) -> LocalDaemonProfile:
        return LocalDaemonProfile.for_target(target, profile_directory=self.profile_directory(target))


@dataclass(frozen=True, slots=True)
class LocalDaemonRecord:
    endpoint: ControlPlaneEndpoint
    pid: int
    runtime_profile_path: str | None = None
    source_digest: str | None = None

    def as_json(self) -> dict[str, tp.Any]:
        opts = (("runtime_profile_path", self.runtime_profile_path), ("source_digest", self.source_digest))
        return {"endpoint": self.endpoint.url, "pid": self.pid, **{k: v for k, v in opts if v is not None}}

    @classmethod
    def from_json(cls, value: dict[str, tp.Any]) -> LocalDaemonRecord | None:
        ep, pid = value.get("endpoint"), value.get("pid")
        profile_path, digest = value.get("runtime_profile_path"), value.get("source_digest")
        bad_pid = isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
        if not isinstance(ep, str) or bad_pid or (profile_path is not None and not isinstance(profile_path, str)):
            return None
        try:
            endpoint = _parse_endpoint(ep)
        except ValueError:
            return None
        return cls(endpoint, pid, profile_path, digest if isinstance(digest, str) else None)


def runtime_profile_identifier(path: Path | None) -> str | None:
    return None if path is None else str(path.expanduser().resolve())


@dataclass(frozen=True, slots=True)
class LocalDaemonResult:
    endpoint: ControlPlaneEndpoint
    state: LocalDaemonState
    pid: int | None
    log_path: Path | None


@dataclass(frozen=True, slots=True)
class LocalDaemonCommand:
    target: LocalDaemonTarget
    log_path: Path
    profile: LocalDaemonProfile
    runtime_profile_path: Path | None = None
    record_path: Path | None = None
    team: bool = False

    @property
    def argv(self) -> tuple[str, ...]:
        p = self.profile
        args = [sys.executable, "-m", "eyvan.server.api.app", "--host", self.target.host]
        args += ["--port", str(self.target.port), "--local-daemon", "--public-url", p.endpoint.url]
        args += [
            "--local-state-path",
            str(p.state_path),
            "--local-artifact-token-key-path",
            str(p.artifact_token_key_path),
        ]
        args += ["--artifact-store-uri", p.artifact_store_uri]
        if self.record_path is not None:
            args += ["--local-daemon-record-path", str(self.record_path)]
        if self.team:
            args.append("--team")
        if self.runtime_profile_path is not None:
            args += ["--runtime-profile", str(self.runtime_profile_path)]
        return (*args, "--log-level", "info")


class LocalDaemonProcess(tp.Protocol):
    @property
    def pid(self) -> int: ...
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


class LocalDaemonLauncher(tp.Protocol):
    def start(self, command: LocalDaemonCommand) -> LocalDaemonProcess: ...


HealthProbe: tp.TypeAlias = tp.Callable[["ControlPlaneEndpoint"], bool]
ProcessArgumentReader: tp.TypeAlias = tp.Callable[[int], tuple[str, ...] | None]


def prepare_owner_only_directory(directory: Path) -> None:
    create_private_directory(directory)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass


def require_owned_directory(
    directory: Path, *, error_type: type[Exception], message: str, require_private: bool = True
) -> os.stat_result:
    meta = directory.lstat()
    bad_mode = not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.geteuid()
    if bad_mode or (require_private and stat.S_IMODE(meta.st_mode) & 0o077):
        raise error_type(message)
    return meta


def require_owner_only_regular_file(path: Path, *, description: str) -> os.stat_result:
    meta = path.lstat()
    if stat.S_ISLNK(meta.st_mode) or not stat.S_ISREG(meta.st_mode):
        raise LocalDaemonStateError(f"local Eyvan {description} {path} must be a regular file")
    return meta


def require_owner_only_record_file(path: Path) -> None:
    meta = require_owner_only_regular_file(path, description="daemon PID record")
    if meta.st_uid != os.geteuid() or stat.S_IMODE(meta.st_mode) & 0o077:
        raise LocalDaemonStateError(
            f"local Eyvan daemon PID record {path} must be owned by the current user and not group- or world-accessible"
        )


def _open_owner_only_fd(path: Path, flags: int, *, description: str) -> int:
    prepare_owner_only_directory(path.parent)
    if path.exists() or path.is_symlink():
        require_owner_only_regular_file(path, description=description)
    try:
        fd = os.open(path, flags | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise LocalDaemonStateError(f"could not open local Eyvan {description} {path}: {exc}") from exc
    try:
        os.fchmod(fd, 0o600)
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_owner_only_log(path: Path) -> tp.BinaryIO:
    fd = _open_owner_only_fd(path, os.O_WRONLY | os.O_APPEND, description="daemon log")
    try:
        return os.fdopen(fd, "ab", closefd=True)
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def owner_only_startup_lock(path: Path) -> tp.Iterator[None]:
    fd = _open_owner_only_fd(path, os.O_RDWR, description="daemon startup lock")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def record_publication_lock(record_path: Path) -> tp.AbstractContextManager[None]:
    return owner_only_startup_lock(record_path.with_name(record_path.name + ".publish.lock"))


def atomic_write_owner_only(
    path: Path,
    text: str,
    *,
    error_type: type[Exception] = LocalDaemonStateError,
    file_label: str = "local Eyvan daemon PID record",
    temp_suffix: str = ".tmp",
) -> None:
    if path.exists() or path.is_symlink():
        require_owner_only_record_file(path)
    s = owner_only_store(
        path, error_type, file_label, 4 * 1024 * 1024, directory_label="local Eyvan directory", temp_suffix=temp_suffix
    )
    s.replace_atomically(text.encode("utf-8"))


def write_owner_only_record(path: Path, record: LocalDaemonRecord) -> None:
    prepare_owner_only_directory(path.parent)
    atomic_write_owner_only(path, json.dumps(record.as_json(), sort_keys=True) + "\n")


def read_owner_only_record(path: Path) -> LocalDaemonRecord | None:
    if not path.exists():
        return None
    require_owner_only_record_file(path)
    try:
        val = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return LocalDaemonRecord.from_json(val) if isinstance(val, dict) and all(isinstance(k, str) for k in val) else None


def _serving_record(endpoint: str | ControlPlaneEndpoint, paths: LocalDaemonPaths | None) -> LocalDaemonRecord | None:
    configured = _parse_endpoint(endpoint)
    if (target := LocalDaemonTarget.from_endpoint(configured)) is None:
        return None
    try:
        rec = read_owner_only_record((paths or LocalDaemonPaths()).record_path(target))
    except (LocalDaemonError, OSError):
        return None
    return rec if rec is not None and rec.endpoint == configured and process_is_alive(rec.pid) else None


def serving_runtime_profile_path(
    endpoint: str | ControlPlaneEndpoint, *, paths: LocalDaemonPaths | None = None
) -> Path | None:
    rec = _serving_record(endpoint, paths)
    return None if rec is None or rec.runtime_profile_path is None else Path(rec.runtime_profile_path)


def serving_source_digest(endpoint: str | ControlPlaneEndpoint, *, paths: LocalDaemonPaths | None = None) -> str | None:
    rec = _serving_record(endpoint, paths)
    return None if rec is None else rec.source_digest


def clear_owner_only_record(path: Path, *, pid: int) -> None:
    if (rec := read_owner_only_record(path)) is not None and rec.pid == pid:
        path.unlink()


def probe_loopback_health(url: str, path: str, *, service: str, timeout_s: float = 0.5) -> bool:
    """Probe a literal loopback health endpoint with a lazy ``httpx`` import."""
    import httpx

    try:
        with httpx.Client(base_url=url, timeout=timeout_s, trust_env=False, follow_redirects=False) as client:
            resp = client.get(path)
        payload = resp.json() if resp.is_success else None
    except (httpx.HTTPError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok" and payload.get("service") == service


def spawn_detached(
    argv: tp.Sequence[str], log_path: Path, *, env: dict[str, str] | None = None
) -> subprocess.Popen[tp.Any]:
    with open_owner_only_log(log_path) as log:
        return subprocess.Popen(
            argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )


def process_is_alive(pid: int) -> bool:
    """Check whether ``pid`` is running (not exited and not an unreaped zombie)."""

    def _sig0() -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    if not _sig0():
        return False
    try:
        done = subprocess.run(("ps", "-o", "state=", "-p", str(pid)), check=False, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError):
        done = None
    return _sig0() if done is None or done.returncode != 0 else not done.stdout.strip().startswith(("Z", "z"))


def _parse_darwin_process_arguments(data: bytes) -> tuple[str, ...] | None:
    import ctypes

    n = ctypes.sizeof(ctypes.c_int)
    if len(data) <= n:
        return None
    argc, exec_end = int.from_bytes(data[:n], sys.byteorder, signed=True), data.find(b"\0", n)
    if argc <= 0 or argc > len(data) or exec_end < 0:
        return None
    parts = data[exec_end + 1 :].lstrip(b"\0").split(b"\0", argc)
    return tuple(os.fsdecode(p) for p in parts[:argc]) if len(parts) > argc else None


def _read_darwin_process_arguments(pid: int) -> tuple[str, ...] | None:
    import ctypes

    try:
        sysctl = ctypes.CDLL(None, use_errno=True).sysctl
        ip, sp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t)
        sysctl.argtypes = [ip, ctypes.c_uint, ctypes.c_void_p, sp, ctypes.c_void_p, ctypes.c_size_t]
        sysctl.restype = ctypes.c_int
        argmax, size = ctypes.c_int(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if (
            sysctl((ctypes.c_int * 2)(1, 8), 2, ctypes.byref(argmax), ctypes.byref(size), None, 0) != 0
            or argmax.value <= 0
        ):
            return None
        buf = ctypes.create_string_buffer(argmax.value)
        size = ctypes.c_size_t(len(buf))
        if sysctl((ctypes.c_int * 3)(1, 49, pid), 3, buf, ctypes.byref(size), None, 0) != 0:
            return None
        return _parse_darwin_process_arguments(buf.raw[: size.value])
    except (AttributeError, OSError, ValueError):
        return None


def _read_process_arguments(pid: int) -> tuple[str, ...] | None:
    if pid <= 0:
        return None
    if sys.platform == "darwin":
        return _read_darwin_process_arguments(pid)
    if sys.platform.startswith("linux"):
        try:
            data = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return None
        return tuple(os.fsdecode(arg) for arg in data[:-1].split(b"\0")) if data and data.endswith(b"\0") else None
    return None


def force_kill_process(pid: int) -> None:
    os.kill(pid, signal.SIGKILL)


def _matches_local_daemon_process(
    arguments: tuple[str, ...] | None,
    target: LocalDaemonTarget,
    *,
    runtime_profile_path: str | None,
    require_local_daemon: bool,
) -> bool:
    if arguments is None:
        return False
    has_app = any(arguments[i : i + 2] == ("-m", "eyvan.server.api.app") for i in range(len(arguments) - 1))
    host_ok = _single_option_value(arguments, "--host") == target.host
    port_ok = _single_option_value(arguments, "--port") == str(target.port)
    flag_ok = not require_local_daemon or "--local-daemon" in arguments
    prof_ok = (
        runtime_profile_path is None or _single_option_value(arguments, "--runtime-profile") == runtime_profile_path
    )
    return has_app and host_ok and port_ok and flag_ok and prof_ok


@dataclass(frozen=True, slots=True)
class HttpLocalDaemonHealthProbe:
    timeout_s: float = 0.25

    def __call__(self, endpoint: ControlPlaneEndpoint) -> bool:
        return probe_loopback_health(endpoint.url, "/api/v1/health", service="eyvan", timeout_s=self.timeout_s)


@dataclass(frozen=True, slots=True)
class SubprocessLocalDaemonLauncher:
    def start(self, command: LocalDaemonCommand) -> LocalDaemonProcess:
        return spawn_detached(command.argv, command.log_path)


@dataclass(frozen=True, slots=True)
class LocalDaemonSupervisor:
    """Start or reuse only a literal-loopback Eyvan server for a client endpoint."""

    paths: LocalDaemonPaths = field(default_factory=LocalDaemonPaths)
    launcher: LocalDaemonLauncher = field(default_factory=SubprocessLocalDaemonLauncher)
    health_probe: HealthProbe = field(default_factory=HttpLocalDaemonHealthProbe)
    startup_timeout_s: float = 90.0
    poll_interval_s: float = 0.1
    clock: Clock = time.monotonic
    sleeper: Sleeper = time.sleep
    process_argument_reader: ProcessArgumentReader = _read_process_arguments
    process_liveness: _ps.ProcessLiveness = process_is_alive
    process_terminator: _ps.ProcessTerminator = lambda pid: os.kill(pid, signal.SIGTERM)
    process_killer: ProcessKiller = force_kill_process

    def __post_init__(self) -> None:
        if self.startup_timeout_s <= 0 or self.poll_interval_s <= 0:
            raise ValueError("startup_timeout_s and poll_interval_s must be positive")

    def _require_target(
        self, endpoint: str | ControlPlaneEndpoint, error_message: str
    ) -> tuple[ControlPlaneEndpoint, LocalDaemonTarget, Path, Path]:
        configured = _parse_endpoint(endpoint)
        if (target := LocalDaemonTarget.from_endpoint(configured)) is None:
            raise LocalDaemonConfigurationError(error_message)
        return configured, target, self.paths.record_path(target), self.paths.log_path(target)

    def ensure(
        self, endpoint: str | ControlPlaneEndpoint, *, runtime_profile_path: Path | None = None
    ) -> LocalDaemonResult:
        configured = _parse_endpoint(endpoint)
        if (target := LocalDaemonTarget.from_endpoint(configured)) is None:
            return LocalDaemonResult(configured, LocalDaemonState.SKIPPED, None, None)
        profile_id = runtime_profile_identifier(runtime_profile_path)
        expanded = Path(profile_id) if profile_id is not None else None
        record_path, log_path = self.paths.record_path(target), self.paths.log_path(target)
        if (existing := self._existing_result(configured, record_path, log_path, profile_id)) is not None:
            return existing

        with owner_only_startup_lock(self.paths.lock_path(target)):
            if (existing := self._existing_result(configured, record_path, log_path, profile_id)) is not None:
                return existing
            command = LocalDaemonCommand(target, log_path, self.paths.profile(target), expanded, record_path)
            try:
                process = self.launcher.start(command)
            except OSError as exc:
                raise LocalDaemonStartupError(configured, log_path, str(exc)) from exc
            read_owner_only_record(record_path)
            try:
                with record_publication_lock(record_path):
                    cur = read_owner_only_record(record_path)
                    if cur is not None and cur.pid != process.pid and self.process_liveness(cur.pid):
                        args = self.process_argument_reader(cur.pid)
                        if _matches_local_daemon_process(
                            args, target, runtime_profile_path=cur.runtime_profile_path, require_local_daemon=True
                        ):
                            stop_owned_process(process)
                            if cur.endpoint == configured and cur.runtime_profile_path == profile_id:
                                return LocalDaemonResult(configured, LocalDaemonState.REUSED, cur.pid, log_path)
                            msg = (
                                f"another Eyvan control plane claimed {configured.url} while this one was starting, "
                                f"under runtime profile {cur.runtime_profile_path}"
                            )
                            raise LocalDaemonStartupError(configured, log_path, msg)
                    if cur is None or cur.pid != process.pid:
                        write_owner_only_record(record_path, LocalDaemonRecord(configured, process.pid, profile_id))
            except BaseException:
                stop_owned_process(process)
                raise
            return self._wait_for_ready(process, configured, record_path, log_path)

    def restart(self, endpoint: str | ControlPlaneEndpoint, *, runtime_profile_path: Path) -> LocalDaemonResult:
        configured, target, record_path, log_path = self._require_target(
            endpoint, "the native GCP runtime can restart only a literal HTTP loopback control plane"
        )
        profile_id = runtime_profile_identifier(runtime_profile_path)
        assert profile_id is not None
        with owner_only_startup_lock(self.paths.lock_path(target)):
            record = read_owner_only_record(record_path)
            if record is None:
                if self.health_probe(configured):
                    raise LocalDaemonConfigurationError(
                        f"a local Eyvan control plane is already listening at {configured.url}, but no "
                        f"owner-only Eyvan PID record identifies it at {record_path}; refusing to stop a process "
                        "this supervisor cannot prove it owns. Either it was started outside Eyvan (stop it "
                        "yourself, then retry), or its record was removed while it kept running."
                    )
            elif record.endpoint != configured:
                raise LocalDaemonConfigurationError(
                    f"the recorded Eyvan control-plane endpoint does not match {configured.url}; refusing to stop it"
                )
            else:
                if self.process_liveness(record.pid):
                    if record.runtime_profile_path not in {None, profile_id}:
                        raise LocalDaemonConfigurationError(
                            f"the local Eyvan control plane at {configured.url} (pid {record.pid}) belongs to "
                            f"native GCP runtime profile {record.runtime_profile_path}, not the selected "
                            f"{profile_id}; refusing to stop it. Select that profile, or stop that control plane "
                            "before running a command against this one."
                        )
                    self._stop_recorded_daemon(record, target, log_path, profile_id)
                clear_owner_only_record(record_path, pid=record.pid)
        return self.ensure(configured, runtime_profile_path=Path(profile_id))

    def stop(self, endpoint: str | ControlPlaneEndpoint) -> LocalDaemonResult:
        configured, target, record_path, log_path = self._require_target(
            endpoint, "the local control plane can stop only a literal HTTP loopback endpoint"
        )
        with owner_only_startup_lock(self.paths.lock_path(target)):
            if (record := read_owner_only_record(record_path)) is not None:
                if record.endpoint != configured:
                    raise LocalDaemonConfigurationError(
                        f"the recorded Eyvan control-plane endpoint does not match {configured.url}; refusing to stop it"
                    )
                if self.process_liveness(record.pid):
                    self._stop_recorded_daemon(record, target, log_path, record.runtime_profile_path or "")
                clear_owner_only_record(record_path, pid=record.pid)
        return LocalDaemonResult(configured, LocalDaemonState.STOPPED, None, log_path)

    def stop_started(self, result: LocalDaemonResult, *, runtime_profile_path: Path) -> None:
        if result.state is not LocalDaemonState.STARTED:
            return
        if result.pid is None:
            raise LocalDaemonConfigurationError("a started local Eyvan control plane must have a PID")
        configured, target, record_path, log_path = self._require_target(
            result.endpoint, "the native GCP runtime can stop only a literal HTTP loopback control plane"
        )
        profile_id = runtime_profile_identifier(runtime_profile_path)
        assert profile_id is not None
        with owner_only_startup_lock(self.paths.lock_path(target)):
            record = read_owner_only_record(record_path)
            if record is None or record.endpoint != configured or record.pid != result.pid:
                raise LocalDaemonConfigurationError(
                    "the newly started local Eyvan control plane is no longer identified by its owner-only PID record"
                )
            if record.runtime_profile_path != profile_id:
                raise LocalDaemonConfigurationError(
                    "the newly started local Eyvan control plane is no longer using the selected native GCP "
                    "runtime profile"
                )
            if self.process_liveness(record.pid):
                self._stop_recorded_daemon(record, target, log_path, profile_id)
            clear_owner_only_record(record_path, pid=record.pid)

    def _stop_recorded_daemon(
        self, record: LocalDaemonRecord, target: LocalDaemonTarget, log_path: Path, expected_profile: str
    ) -> None:
        req = record.runtime_profile_path is not None
        exp = expected_profile if req else None

        def _verify(pid: int) -> bool:
            return _matches_local_daemon_process(
                self.process_argument_reader(pid), target, runtime_profile_path=exp, require_local_daemon=req
            )

        _ps.stop_recorded_managed_process(
            record.pid,
            endpoint_url=target.endpoint.url,
            log_path=log_path,
            process_label="Eyvan control-plane",
            error_type=LocalDaemonConfigurationError,
            process_liveness=self.process_liveness,
            process_verifier=_verify,
            process_terminator=self.process_terminator,
            process_killer=self.process_killer,
            graceful_timeout_s=min(self.startup_timeout_s, 10.0),
            forced_timeout_s=min(self.startup_timeout_s, 5.0),
            poll_interval_s=self.poll_interval_s,
            clock=self.clock,
            sleeper=self.sleeper,
        )

    def _existing_result(
        self, endpoint: ControlPlaneEndpoint, record_path: Path, log_path: Path, runtime_profile_path: str | None
    ) -> LocalDaemonResult | None:
        if not self.health_probe(endpoint):
            return None
        record = read_owner_only_record(record_path)
        if record is None or record.endpoint != endpoint or not process_is_alive(record.pid):
            if runtime_profile_path is None:
                return LocalDaemonResult(endpoint, LocalDaemonState.REUSED, None, log_path)
            if record is None:
                msg = (
                    f"no owner-only PID record exists at {record_path}. "
                    "It was started outside Eyvan, or its record was removed while it kept running."
                )
            elif record.endpoint != endpoint:
                msg = (
                    f"the record at {record_path} names endpoint {record.endpoint.url}. "
                    "That record belongs to a different control plane."
                )
            elif record.runtime_profile_path == runtime_profile_path:
                return LocalDaemonResult(endpoint, LocalDaemonState.REUSED, None, log_path)
            else:
                msg = (
                    f"the record at {record_path} names pid {record.pid}, which is not running, and runtime profile "
                    f"{record.runtime_profile_path}. That record belongs to a control plane started with a different "
                    "runtime profile; select that profile, or stop that listener."
                )
            raise LocalDaemonConfigurationError(
                f"a local Eyvan control plane is already listening at {endpoint.url}, but this supervisor "
                f"cannot prove it owns it: {msg}"
            )
        if record.runtime_profile_path != runtime_profile_path:
            raise LocalDaemonConfigurationError(
                f"the local Eyvan control plane at {endpoint.url} is running with a different runtime profile"
            )
        return LocalDaemonResult(endpoint, LocalDaemonState.REUSED, record.pid, log_path)

    def _wait_for_ready(
        self, process: LocalDaemonProcess, endpoint: ControlPlaneEndpoint, record_path: Path, log_path: Path
    ) -> LocalDaemonResult:
        deadline = self.clock() + self.startup_timeout_s
        while True:
            if self.health_probe(endpoint):
                return LocalDaemonResult(endpoint, LocalDaemonState.STARTED, process.pid, log_path)
            if (exit_code := process.poll()) is not None:
                clear_owner_only_record(record_path, pid=process.pid)
                raise LocalDaemonStartupError(endpoint, log_path, f"server process exited with status {exit_code}")
            if (remaining := deadline - self.clock()) <= 0:
                msg = (
                    f"server did not answer within {self.startup_timeout_s:.0f}s and is still starting; "
                    "it was left running -- re-run this command to adopt it once it is healthy"
                )
                raise LocalDaemonStartupError(endpoint, log_path, msg)
            self.sleeper(min(self.poll_interval_s, remaining))


def stop_owned_process(process: LocalDaemonProcess) -> None:
    if process.poll() is not None:
        return
    for action in (process.terminate, process.kill):
        try:
            action()
            process.wait(timeout=2.0)
            return
        except (OSError, subprocess.TimeoutExpired):
            continue


def ensure_loopback_control_plane(
    endpoint: str | ControlPlaneEndpoint, *, runtime_profile_path: Path | None = None
) -> LocalDaemonResult:
    return LocalDaemonSupervisor().ensure(endpoint, runtime_profile_path=runtime_profile_path)
