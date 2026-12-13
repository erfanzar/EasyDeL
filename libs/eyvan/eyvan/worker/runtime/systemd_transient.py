# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Native systemd transient-service executor for single-host Eyvan cells."""

from __future__ import annotations

import fcntl
import json
import os
import re
import selectors
import shlex
import stat
import subprocess
import tempfile
import time
import typing as tp
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import ExecutionWorkloadObservation, ExecutionWorkloadStatus, MutationContext
from eyvan.secrets import redact_secret_material
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime._multihost_site import (
    CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_REASON,
    extract_cross_region_ban_marker,
)
from eyvan.worker.runtime.log_records import LogPage, parse_journal_json
from eyvan.worker.runtime.preemption import CHECKPOINT_RECEIPT_PATH_ENV, RECLAIM_NOTICE_PATH_ENV
from eyvan.worker.runtime.secret_materialization import (
    SecretMaterializationError,
    materialize_secrets,
    secret_environment_keys,
)

_MULTIHOST_SITE_PATH = _rc.MULTIHOST_SITE_PATH
_checkpoint_rank = _rc.checkpoint_rank
_ensure_private_directory = _rc.ensure_owned_directory
_fsync_directory = _rc.fsync_directory
_optional_int = _rc.optional_int
_rank_checkpoint_uri = _rc.rank_checkpoint_uri
_rank_profile_uri = _rc.rank_profile_uri
_record_lock_path = _rc.record_lock_path
_with_cross_region_pythonpath = _rc.with_cross_region_pythonpath

_RECOVERABLE_CGROUP_INDETERMINATE = "cannot observe systemd workload cgroup before completion"
_UNRECOVERABLE_INDETERMINATE_FIELD = "indeterminate_unrecoverable"
_DEFINITIVE_ACTIVE_STATES = frozenset(("failed", "inactive"))
_EXITED_EXEC_MAIN_CODES = frozenset(("1", "exited"))
_FAILURE_JOURNAL_LINES, _FAILURE_EXCERPT_LIMIT, _INLINE_SETUP_LIMIT_BYTES, _RETIRE_KEY_INCARNATION_WINDOW = (
    40,
    240,
    1024,
    8,
)
_FAILURE_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit|Timeout):")
_FAILURE_EXCEPTION_ANYWHERE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):")
_SYSTEMD_LIFECYCLE_LINE = re.compile(
    r"^(?:\S+\.service: (?:Main process exited|Failed with result|Deactivated|Consumed|Scheduled restart)"
    r"|(?:Started|Starting|Stopped|Stopping) (?:/|\S+\.service\b))"
)
_SYSTEMD_IDENTITY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*\Z")
_ATOMIC_ENV_TEMPORARY = re.compile(r"\.(?P<digest>[0-9a-f]{64})\.env\.[A-Za-z0-9_-]+\Z")
_ATOMIC_JSON_TEMPORARY = re.compile(r"\.(?P<digest>[0-9a-f]{64})\.json\.[A-Za-z0-9_-]+\Z")
_STARTUP_LOCK_NAME = ".startup.lock"
_DURABLE_DIAGNOSTIC_FIELDS = frozenset("detail error message stderr stdout unit_collection_error".split())
_OUTPUT_SUPPRESSED = "output suppressed for secret-bearing execution"
_SECRET_CROSS_REGION_BAN_MESSAGE = (
    f"{CROSS_REGION_TRANSFER_BANNED_REASON}: workload exited with code "
    f"{CROSS_REGION_TRANSFER_BANNED_EXIT_CODE} (details redacted because secret mounts are active)"
)
_DEPENDENCY_ENTRY_MODULE = "eyvan.worker.runtime.dependency_entry"
_DEPENDENCY_ENTRY_SCRIPT_SUFFIX = "/dependency_entry.py"
_SHOW_PROPERTIES = tuple(
    "LoadState ActiveState SubState Result ExecMainCode ExecMainStatus ControlGroup MainPID".split()
)
_PROTECTED_RECORD_FIELDS = frozenset(
    "remote_id unit_name status message generation fencing_token idempotency_key incarnation retire_keys retired "
    "retire_cleanup_pending entrypoint environment metadata secret_bearing exit_type_cgroup boot_id stop_requested "
    "created_at updated_at started_at finished_at".split()
)


@dataclass(frozen=True, slots=True)
class SystemdCommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


SystemdCommandRunner = tp.Callable[[tuple[str, ...]], SystemdCommandResult]
CgroupProcessesReader = tp.Callable[[str], bool | None]
CgroupPidsReader = tp.Callable[[str], tuple[int, ...] | None]


class SystemdLogsUnavailableError(RuntimeError):
    def __init__(self, unit_name: str, stderr: str) -> None:
        self.unit_name, self.stderr = unit_name, redact_secret_material(stderr)
        super().__init__(f"cannot read systemd journal for unit {unit_name!r}: {self.stderr or 'journalctl failed'}")


class _InvalidDurableRecord(ValueError):
    pass


def systemd_unit_name(remote_id: str) -> str:
    return _rc.safe_prefixed_name(remote_id, prefix="eyvan", suffix=".service", label="systemd")


def _secret_safe_message(message: str, *, suppress_diagnostics: bool) -> str:
    if not suppress_diagnostics:
        return redact_secret_material(message)
    if message.lower().startswith(f"{CROSS_REGION_TRANSFER_BANNED_REASON}:"):
        return _SECRET_CROSS_REGION_BAN_MESSAGE
    return _OUTPUT_SUPPRESSED


def _safe_detail(record: tp.Mapping[str, JsonValue], raw: str) -> str:
    return _OUTPUT_SUPPRESSED if _record_secret_bearing(record) else redact_secret_material(raw)


def _is_recoverable_indeterminate(record: tp.Mapping[str, JsonValue]) -> bool:
    return record.get(_UNRECOVERABLE_INDETERMINATE_FIELD) is not True


def _contains_secret_scaffolding(value: JsonValue) -> bool:
    if isinstance(value, dict):
        return any(
            (isinstance(k, str) and k.startswith("EYVAN_SECRET_")) or _contains_secret_scaffolding(v)
            for k, v in value.items()
        )
    return isinstance(value, list) and any(_contains_secret_scaffolding(v) for v in value)


def _record_secret_bearing(record: tp.Mapping[str, JsonValue]) -> bool:
    flag = record.get("secret_bearing")
    return (
        flag is True or (flag is not None and not isinstance(flag, bool)) or _contains_secret_scaffolding(dict(record))
    )


def _sanitize_durable_value(
    value: JsonValue, *, field: str | None = None, suppress_diagnostics: bool = False
) -> JsonValue:
    if isinstance(value, dict):
        return {
            k: _sanitize_durable_value(v, field=k, suppress_diagnostics=suppress_diagnostics)
            for k, v in value.items()
            if not k.startswith("EYVAN_SECRET_")
        }
    if isinstance(value, list):
        return [_sanitize_durable_value(v, field=field, suppress_diagnostics=suppress_diagnostics) for v in value]
    if isinstance(value, str) and field in _DURABLE_DIAGNOSTIC_FIELDS:
        return _secret_safe_message(value, suppress_diagnostics=suppress_diagnostics)
    return value


def _atomic_write_guarded(path: Path, text: str, *, cleanup_error: str, unlink_published_on_error: bool = False) -> None:
    _rc.atomic_write_text(
        path,
        text,
        guard_lock=path.parent.parent / _STARTUP_LOCK_NAME,
        unlink_published_on_error=unlink_published_on_error,
        cleanup_error=cleanup_error,
        mkstemp_fn=tempfile.mkstemp,
        flock_fn=fcntl.flock,
        fsync_dir_fn=_fsync_directory,
    )


def _atomic_write_json(path: Path, value: tp.Mapping[str, JsonValue]) -> None:
    copied: JsonObject = dict(value)
    copied["secret_bearing"] = sb = _record_secret_bearing(copied)
    _atomic_write_guarded(
        path,
        json.dumps(_sanitize_durable_value(copied, suppress_diagnostics=sb), sort_keys=True, separators=(",", ":")),
        cleanup_error="could not durably remove an atomic JSON temporary file",
    )


def _escape_systemd_exec_arg(value: str) -> str:
    return value.replace("$", "$$")


def _extract_stageable_setup_payload(entrypoint: str) -> tuple[list[str], int, int, str] | None:
    if (parts := _rc.split_safe_shell_command(entrypoint)) is None:
        return None
    start = next(
        (
            i + 1
            for i, p in enumerate(parts)
            if p != "--"
            and (
                (i >= 2 and parts[i - 1] == "-m" and p == _DEPENDENCY_ENTRY_MODULE)
                or (i >= 1 and p.endswith(_DEPENDENCY_ENTRY_SCRIPT_SUFFIX))
            )
        ),
        None,
    )
    if start is None or "--" in parts[:start]:
        return None
    i = start
    while i < len(parts) and (tok := parts[i]) != "--":
        if tok == "--require":
            i += 2
        elif tok == "--setup" and i + 1 < len(parts):
            end, payload = i + 2, parts[i + 1]
            return (
                (parts, i, end, payload)
                if ("%" in payload or len(payload.encode()) > _INLINE_SETUP_LIMIT_BYTES)
                else None
            )
        elif tok.startswith("--setup="):
            payload = tok.removeprefix("--setup=")
            return (
                (parts, i, i + 1, payload)
                if ("%" in payload or len(payload.encode()) > _INLINE_SETUP_LIMIT_BYTES)
                else None
            )
        else:
            i += 1
    return None


def _validate_nul_newline_free_env(environment: tp.Mapping[str, str], *, prefix: str) -> None:
    for name, value in environment.items():
        if not isinstance(name, str) or not _rc.ENVIRONMENT_NAME_RE.fullmatch(name):
            raise ValueError(f"{prefix}environment variable names must be valid shell identifiers")
        if not isinstance(value, str) or "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError(f"{prefix}environment variable {name!r} must be a NUL- and newline-free string")


def _write_environment_file(path: Path, environment: tp.Mapping[str, str], *, systemd: bool = False) -> None:
    """Atomically write one owner-only env file without line injection."""
    _validate_nul_newline_free_env(environment, prefix="")
    lines = [
        f"{name}="
        + (
            '"' + "".join("\\" + ch if ch in '\\"$`' else ch for ch in value) + '"'
            if systemd and (value.startswith(("'", '"')) or "\\" in value or value != value.strip(" \t"))
            else value
        )
        + "\n"
        for name, value in sorted(environment.items())
    ]
    _atomic_write_guarded(
        path,
        "".join(lines),
        unlink_published_on_error=True,
        cleanup_error="could not durably remove a failed workload environment file",
    )


def _load_json(path: Path) -> JsonObject | None:
    return _rc.load_json_object(path, label="systemd")


def _durable_observation(remote_id: str, record: tp.Mapping[str, JsonValue]) -> ExecutionWorkloadObservation:
    if "remote_id" not in record:
        raise _InvalidDurableRecord(f"systemd execution {remote_id!r} has no persisted remote ID")
    if not isinstance(stored_id := record["remote_id"], str) or not stored_id:
        raise _InvalidDurableRecord(f"systemd execution {remote_id!r} has an invalid persisted remote ID")
    if stored_id != remote_id:
        raise _InvalidDurableRecord(f"systemd execution record belongs to {stored_id!r}, not {remote_id!r}")
    if "message" not in record:
        raise _InvalidDurableRecord(f"systemd execution {remote_id!r} has no persisted message")
    if not isinstance(raw_msg := record["message"], str):
        raise _InvalidDurableRecord(f"systemd execution {remote_id!r} has a non-string persisted message")
    status = _rc.parse_persisted_status(
        remote_id, record, label="systemd", allowed=_rc.DURABLE_STATES, exc_cls=_InvalidDurableRecord
    )
    message = _secret_safe_message(raw_msg, suppress_diagnostics=_record_secret_bearing(record))
    if status is ExecutionWorkloadStatus.INDETERMINATE and not message:
        raise _InvalidDurableRecord(f"systemd execution {remote_id!r} has an indeterminate status without a reason")
    return ExecutionWorkloadObservation(remote_id, status, message)


def _known_status(record: tp.Mapping[str, JsonValue]) -> ExecutionWorkloadStatus | None:
    try:
        return _rc.parse_persisted_status(
            "<record>", record, label="systemd", allowed=_rc.DURABLE_STATES, exc_cls=_InvalidDurableRecord
        )
    except _InvalidDurableRecord:
        return None


def _incarnation(record: tp.Mapping[str, JsonValue]) -> int:
    if type(value := record.get("incarnation", 0)) is not int or value < 0:
        raise RuntimeError("invalid systemd execution incarnation")
    return value


def _sweep_atomic_temporary_directory(directory: Path, *, pattern: re.Pattern[str]) -> None:
    fd, removed = _rc.open_directory_no_follow(directory), False
    try:
        meta = os.fstat(fd)
        if meta.st_uid != os.geteuid() or stat.S_IMODE(meta.st_mode) & 0o077:
            raise RuntimeError("runtime temporary directory is not private")
        with os.scandir(fd) as entries:
            names = sorted(e.name for e in entries)
        for name in names:
            if pattern.fullmatch(name) is None:
                if name.startswith("."):
                    raise RuntimeError("runtime temporary directory contains an unexpected hidden entry")
                continue
            try:
                entry_meta = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(entry_meta.st_mode) or entry_meta.st_uid != os.geteuid() or entry_meta.st_nlink != 1:
                raise RuntimeError("runtime atomic temporary entry is unsafe")
            try:
                os.unlink(name, dir_fd=fd)
                removed = True
            except FileNotFoundError:
                continue
    finally:
        try:
            if removed:
                os.fsync(fd)
        finally:
            os.close(fd)


def _cgroup_pids(control_group: str) -> tuple[int, ...] | None:
    if not isinstance(control_group, str) or not control_group.startswith("/"):
        return None
    parts = tuple(p for p in control_group.split("/") if p)
    if not parts or any(p in {".", ".."} for p in parts):
        return None
    try:
        text = (Path("/sys/fs/cgroup").joinpath(*parts) / "cgroup.procs").read_text(encoding="utf-8")
        return tuple(int(c) for line in text.splitlines() if (c := line.strip()))
    except (OSError, ValueError):
        return None


def _cgroup_has_processes(control_group: str) -> bool | None:
    return None if (pids := _cgroup_pids(control_group)) is None else bool(pids)


def _environment(spec: tp.Mapping[str, JsonValue]) -> dict[str, str]:
    return _rc.extract_spec_environment(spec, label="native-systemd", strict_names=True, forbid_newlines=True)


def _systemd_journal_runner(command: tuple[str, ...], *, limit: int, timeout_s: float) -> SystemdCommandResult:
    """Read up to ``limit`` journal lines with bounded 8 MiB pipe capture."""
    max_bytes, output, errors = 8 * 1024 * 1024, bytearray(), bytearray()
    deadline, process = time.monotonic() + timeout_s, None
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert process.stdout is not None and process.stderr is not None
        with selectors.DefaultSelector() as sel:
            sel.register(process.stdout, selectors.EVENT_READ, True)
            sel.register(process.stderr, selectors.EVENT_READ, False)
            lines = scanned = 0
            while sel.get_map():
                if (remaining := deadline - time.monotonic()) <= 0:
                    return SystemdCommandResult(127, stderr="journalctl page read timed out")
                for key, _ in sel.select(remaining):
                    if not (chunk := os.read(key.fd, 65536)):
                        sel.unregister(key.fileobj)
                    elif not key.data:
                        errors.extend(chunk)
                        del errors[:-8192]
                    else:
                        output.extend(chunk)
                        while (nl := output.find(b"\n", scanned)) >= 0:
                            scanned, lines = nl + 1, lines + 1
                            if lines >= max(1, limit):
                                if scanned > max_bytes:
                                    return SystemdCommandResult(127, stderr="journalctl page exceeds byte limit")
                                return SystemdCommandResult(0, output[:scanned].decode("utf-8", "replace"))
                        if len(output) > max_bytes:
                            return SystemdCommandResult(127, stderr="journalctl page exceeds byte limit")
        rc = process.wait(timeout=max(0.001, deadline - time.monotonic()))
        return SystemdCommandResult(rc, output.decode("utf-8", "replace"), errors.decode("utf-8", "replace"))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return SystemdCommandResult(127, stderr=str(exc))
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            for s in (process.stdout, process.stderr):
                if s is not None:
                    s.close()


class SystemdTransientServiceExecutor:
    """Execute fenced native workloads as durable systemd transient services."""

    def __init__(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        command_runner: SystemdCommandRunner | None = None,
        boot_id_reader: tp.Callable[[], str | None] | None = None,
        cgroup_processes_reader: CgroupProcessesReader | None = None,
        cgroup_pids_reader: CgroupPidsReader | None = None,
        failure_journal_reader: tp.Callable[[str], str | None] | None = None,
        use_exit_type_cgroup: bool = False,
        workload_user: str | None = None,
        workload_group: str | None = None,
        workload_directory: str | os.PathLike[str] | None = None,
        base_environment: tp.Mapping[str, str] | None = None,
        command_timeout_s: float = 315.0,
        _defer_startup_recovery: bool = False,
    ) -> None:
        if command_timeout_s <= 0:
            raise ValueError("systemd command timeout must be positive")
        if not isinstance(_defer_startup_recovery, bool):
            raise ValueError("systemd startup recovery deferral must be a boolean")
        if not isinstance(use_exit_type_cgroup, bool):
            raise ValueError("systemd ExitType cgroup setting must be a boolean")
        for label, ident in (("workload user", workload_user), ("workload group", workload_group)):
            if ident is not None and (not isinstance(ident, str) or not _SYSTEMD_IDENTITY.fullmatch(ident)):
                raise ValueError(f"systemd {label} must be a valid local identity")
        if workload_group is not None and workload_user is None:
            raise ValueError("systemd workload group requires a workload user")
        if workload_directory is not None and (
            not isinstance(workload_directory, (str, os.PathLike)) or not Path(workload_directory).is_absolute()
        ):
            raise ValueError("systemd workload directory must be absolute")
        _validate_nul_newline_free_env(base_environment or {}, prefix="systemd base ")
        self.state_dir = (
            Path(state_dir).expanduser()
            if state_dir is not None
            else _rc.default_runtime_dir("EYVAN_SYSTEMD_RUNTIME_DIR", "systemd-runtime")
        )
        self.jobs_dir, self.workloads_dir = self.state_dir / "jobs", self.state_dir / "workloads"
        self.env_dir, self.setup_dir, self.notices_dir = (
            self.state_dir / "env",
            self.state_dir / "setup",
            self.state_dir / "notices",
        )
        for directory in (self.state_dir, self.jobs_dir, self.workloads_dir, self.env_dir):
            _ensure_private_directory(directory)
        self._command_timeout_s, self._custom_command_runner = command_timeout_s, command_runner is not None
        self._command_runner = command_runner or self._default_runner
        self._boot_id_reader = boot_id_reader or self._default_boot_id
        self._cgroup_pids_reader = cgroup_pids_reader or _cgroup_pids
        self._failure_journal_reader = failure_journal_reader or self._read_failure_journal
        self._cgroup_processes_reader = cgroup_processes_reader or (
            _cgroup_has_processes
            if cgroup_pids_reader is None
            else (lambda g: None if (p := cgroup_pids_reader(g)) is None else bool(p))
        )
        self._use_exit_type_cgroup = use_exit_type_cgroup
        self._workload_user, self._workload_group = workload_user, workload_group
        self._workload_directory = str(workload_directory) if workload_directory is not None else None
        self._base_environment = dict(base_environment or {})
        if not _defer_startup_recovery:
            self._recover_startup()

    def _default_runner(self, command: tuple[str, ...]) -> SystemdCommandResult:
        try:
            r = subprocess.run(command, check=False, capture_output=True, text=True, timeout=self._command_timeout_s)
            return SystemdCommandResult(r.returncode, r.stdout or "", r.stderr or "")
        except (OSError, subprocess.TimeoutExpired) as exc:
            return SystemdCommandResult(127, stderr=str(exc))

    @staticmethod
    def _default_boot_id() -> str | None:
        try:
            return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
        except OSError:
            return None

    @staticmethod
    def _lock(path: Path, *, shared: bool = False):
        return _rc.file_lock(path, shared=shared, flock_fn=fcntl.flock)

    @contextmanager
    def _locked_record(self, record_path: Path) -> tp.Iterator[JsonObject | None]:
        with self._lock(_record_lock_path(record_path)):
            yield _load_json(record_path)

    def _record_path(self, remote_id: str) -> Path:
        return self.jobs_dir / f"{_rc.record_name(remote_id)}.json"

    def _workload_fence_path(self, workload_id: str) -> Path:
        return self.workloads_dir / f"{_rc.record_name(workload_id)}.json"

    def _environment_file_path(self, remote_id: str) -> Path:
        return self.env_dir / f"{_rc.record_name(remote_id)}.env"

    def _environment_file_paths(self, remote_id: str) -> tuple[Path, ...]:
        return (self._environment_file_path(remote_id),)

    def _read_locked_record(self, remote_id: str) -> JsonObject | None:
        with self._locked_record(self._record_path(remote_id)) as record:
            return record

    def _inspect_unit_record(self, remote_id: str) -> tuple[JsonObject | None, str | None, str, bool]:
        if (record := self._read_locked_record(remote_id)) is None:
            return None, None, "no durable execution record", False
        if _record_secret_bearing(record):
            return record, None, _OUTPUT_SUPPRESSED, True
        if (unit_name := _rc.nonempty_str(record, "unit_name")) is None:
            return record, None, "execution record has no unit", False
        return record, unit_name, "", False

    def _workload_root(self) -> Path | None:
        if (
            self._workload_directory is not None
            and not (root := Path(self._workload_directory)).is_symlink()
            and root.is_dir()
        ):
            return root
        return None

    def _notice_file_paths(self, remote_id: str) -> tuple[Path, Path, int]:
        d_hex = _rc.record_name(remote_id)
        if (root := self._workload_root()) is not None:
            d = root / ".eyvan-notices"
            return d / f"{d_hex}.reclaim.json", d / f"{d_hex}.checkpoint.json", 0o644
        return self.notices_dir / f"{d_hex}.reclaim.json", self.notices_dir / f"{d_hex}.checkpoint.json", 0o600

    def _setup_file_paths(self, remote_id: str) -> tuple[Path, Path, int, int]:
        fn = f"{_rc.record_name(remote_id)}.json"
        if (root := self._workload_root()) is not None:
            return root / ".eyvan-setup" / fn, root / ".eyvan-setup" / fn, 0o755, 0o644
        return self.setup_dir / fn, self.setup_dir / fn, 0o700, 0o600

    def _setup_file_host_paths(self, remote_id: str) -> tuple[Path, ...]:
        fn = f"{_rc.record_name(remote_id)}.json"
        return (
            self.setup_dir / fn,
            *((Path(self._workload_directory) / ".eyvan-setup" / fn,) if self._workload_directory else ()),
        )

    def _stage_setup_file(self, remote_id: str, spec: tp.Mapping[str, JsonValue]) -> None:
        if isinstance(ep := spec.get("entrypoint"), str) and (ext := _extract_stageable_setup_payload(ep)) is not None:
            host_path, _, dir_mode, file_mode = self._setup_file_paths(remote_id)
            _rc.atomic_write_text(
                host_path,
                ext[3],
                dir_mode=dir_mode,
                file_mode=file_mode,
                dir_label="runtime setup",
                cleanup_error="could not durably remove a staged setup temporary file",
            )

    def _rewrite_staged_setup_entrypoint(self, entrypoint: str, remote_id: str) -> str:
        if (ext := _extract_stageable_setup_payload(entrypoint)) is None:
            return entrypoint
        parts, start, end, _ = ext
        return shlex.join([*parts[:start], "--setup-file", str(self._setup_file_paths(remote_id)[1]), *parts[end:]])

    @staticmethod
    def _unlink_paths(paths: tp.Iterable[Path], error_message: str) -> None:
        for path in paths:
            try:
                _rc.durable_unlink(path, fsync_dir_fn=_fsync_directory)
            except OSError:
                raise RuntimeError(error_message) from None

    def _remove_setup_files(self, record: tp.Mapping[str, JsonValue], *, runtime_absent: bool = False) -> None:
        if (_known_status(record) in _rc.TERMINAL_STATES or runtime_absent) and (
            remote_id := _rc.nonempty_str(record, "remote_id")
        ):
            self._unlink_paths(self._setup_file_host_paths(remote_id), "could not remove staged workload setup file")

    def _environment_temporary_directories(self) -> tuple[Path, ...]:
        return (self.env_dir,)

    def _recover_startup(self) -> None:
        try:
            with self._lock(self.state_dir / _STARTUP_LOCK_NAME):
                for d in self._environment_temporary_directories():
                    _sweep_atomic_temporary_directory(d, pattern=_ATOMIC_ENV_TEMPORARY)
                for d in (self.jobs_dir, self.workloads_dir):
                    _sweep_atomic_temporary_directory(d, pattern=_ATOMIC_JSON_TEMPORARY)
        except Exception:
            raise RuntimeError("could not safely recover atomic runtime temporary files") from None

        for record_path in sorted(self.jobs_dir.glob("*.json")):
            if record_path.is_symlink():
                raise RuntimeError("could not safely recover a systemd execution record")
            with self._lock(_record_lock_path(record_path)):
                try:
                    record = _load_json(record_path)
                except Exception:
                    raise RuntimeError("could not safely recover a systemd execution record") from None
                if record is None:
                    continue
                record["secret_bearing"] = _record_secret_bearing(record)
                remote_id = _rc.nonempty_str(record, "remote_id")
                _atomic_write_json(record_path, record)
                if remote_id is None or self._record_path(remote_id).name != record_path.name:
                    raise RuntimeError("could not safely recover a systemd execution record")
            self.status(remote_id)

    def _remove_environment_files(
        self, record: JsonObject, *, runtime_absent: bool = False, environment_consumed: bool = False
    ) -> None:
        if _known_status(record) not in _rc.TERMINAL_STATES and not runtime_absent and not environment_consumed:
            return
        remote_id = _rc.require_record_field(
            record, "remote_id", "cannot remove workload environment for a record without a remote ID"
        )
        self._unlink_paths(
            self._environment_file_paths(remote_id), "could not remove owner-only workload environment file"
        )
        record["environment_collected"], record["updated_at"] = True, _rc.utcnow()

    @staticmethod
    def _resolved_launch_environment(environment: tp.Mapping[str, str]) -> dict[str, str]:
        resolved = materialize_secrets(environment)
        secret_keys = set(secret_environment_keys(environment))
        return {**{k: v for k, v in environment.items() if k not in secret_keys}, **resolved}

    @staticmethod
    def _validate_fence(remote_id: str, record: tp.Mapping[str, JsonValue], context: MutationContext) -> None:
        _rc.validate_record_fence(remote_id, record, context, label="systemd")

    def _run(self, command: tuple[str, ...]) -> SystemdCommandResult:
        try:
            return self._command_runner(command)
        except Exception as exc:
            return SystemdCommandResult(127, stderr=str(exc))

    def _show_unit(self, unit_name: str) -> tuple[str, dict[str, str] | None, str]:
        r = self._run(("systemctl", "show", "--no-pager", *(f"--property={p}" for p in _SHOW_PROPERTIES), unit_name))
        props = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
        detail = redact_secret_material(r.stderr.strip())
        if props.get("LoadState") == "not-found" or r.returncode == 4:
            return "missing", None, detail or "systemd unit is absent"
        active = props.get("ActiveState", "").lower()
        definitive_unloadable = active in _DEFINITIVE_ACTIVE_STATES or (
            active == "active"
            and props.get("SubState", "").lower() == "exited"
            and props.get("Result", "").lower() == "success"
            and props.get("ExecMainCode", "").lower() in _EXITED_EXEC_MAIN_CODES
            and props.get("ExecMainStatus", "").strip() == "0"
        )
        if r.returncode != 0 or (props.get("LoadState") != "loaded" and not definitive_unloadable):
            return "unavailable", None, detail or "systemctl show did not return a loaded unit"
        return "present", props, detail

    def _status_from_properties(
        self, record: tp.Mapping[str, JsonValue], properties: tp.Mapping[str, str]
    ) -> tuple[ExecutionWorkloadStatus, str]:
        active, substate = properties.get("ActiveState", "").lower(), properties.get("SubState", "").lower()
        result, main_status = properties.get("Result", "").lower(), properties.get("ExecMainStatus", "")
        stop_requested = self._record_boolean(record, "stop_requested")
        reclaim_notified = record.get("reclaim_notified") is True

        if active == "activating":
            return ExecutionWorkloadStatus.PENDING, "systemd service is starting"
        if active in {"active", "reloading"}:
            if substate != "exited":
                return ExecutionWorkloadStatus.RUNNING, "systemd service is running"
            if not self._record_boolean(record, "exit_type_cgroup") and (cg := properties.get("ControlGroup", "")):
                try:
                    has_procs = self._cgroup_processes_reader(cg)
                except Exception:
                    has_procs = None
                if has_procs is True:
                    return ExecutionWorkloadStatus.RUNNING, "systemd service still has workload cgroup processes"
                if has_procs is not False:
                    return ExecutionWorkloadStatus.INDETERMINATE, _RECOVERABLE_CGROUP_INDETERMINATE
            if reclaim_notified:
                return ExecutionWorkloadStatus.STOPPED, "systemd service exited after graceful reclaim notice"
            return ExecutionWorkloadStatus.SUCCEEDED, "systemd service completed successfully"
        if active == "deactivating":
            return ExecutionWorkloadStatus.RUNNING, "systemd service is stopping"
        if active in {"inactive", "failed"}:
            if stop_requested:
                return ExecutionWorkloadStatus.STOPPED, "systemd service stopped by Eyvan"
            if main_status.strip() == str(CROSS_REGION_TRANSFER_BANNED_EXIT_CODE):
                return self._cross_region_banned(record)
            if reclaim_notified:
                return ExecutionWorkloadStatus.STOPPED, "systemd service exited after graceful reclaim notice"
            if active == "inactive":
                msg = (
                    "systemd service became inactive before Eyvan observed completion"
                    if result in {"", "success"} and main_status in {"", "0"}
                    else f"systemd service exited with result {result or 'unknown'}"
                )
                return self._failed(record, msg)
            return self._failed(record, f"systemd service failed with result {result or 'unknown'}")
        return (
            ExecutionWorkloadStatus.INDETERMINATE,
            f"systemd service reported unexpected ActiveState={active or 'missing'}",
        )

    def _cross_region_banned(self, record: tp.Mapping[str, JsonValue]) -> tuple[ExecutionWorkloadStatus, str]:
        if _record_secret_bearing(record):
            return ExecutionWorkloadStatus.FAILED, _SECRET_CROSS_REGION_BAN_MESSAGE
        unit_name = _rc.nonempty_str(record, "unit_name")
        tail = self._failure_journal_reader(unit_name) if unit_name else None
        if detail := extract_cross_region_ban_marker(tail):
            return ExecutionWorkloadStatus.FAILED, f"{CROSS_REGION_TRANSFER_BANNED_REASON}: {detail}"
        return (
            ExecutionWorkloadStatus.FAILED,
            f"{CROSS_REGION_TRANSFER_BANNED_REASON}: workload terminated with exit code "
            f"{CROSS_REGION_TRANSFER_BANNED_EXIT_CODE}",
        )

    def _failed(self, record: tp.Mapping[str, JsonValue], message: str) -> tuple[ExecutionWorkloadStatus, str]:
        if (unit := _rc.nonempty_str(record, "unit_name")) is not None and (tail := self._failure_journal_reader(unit)):
            lines = [s for line in tail.splitlines() if (s := line.strip()) and not _SYSTEMD_LIFECYCLE_LINE.match(s)]
            if lines:
                excerpt = next(
                    (line for line in reversed(lines) if _FAILURE_EXCEPTION_LINE.match(line)),
                    next((line for line in reversed(lines) if _FAILURE_EXCEPTION_ANYWHERE.search(line)), lines[-1]),
                )[:_FAILURE_EXCERPT_LIMIT]
                if excerpt:
                    return ExecutionWorkloadStatus.FAILED, f"{message}; worker output ended with: {excerpt}"
        return ExecutionWorkloadStatus.FAILED, message

    def _read_failure_journal(self, unit_name: str) -> str | None:
        try:
            r = self._run(
                ("journalctl", "--no-pager", "--output=cat", f"--unit={unit_name}", f"--lines={_FAILURE_JOURNAL_LINES}")
            )
        except Exception:
            return None
        return redact_secret_material(r.stdout) if r.returncode == 0 else None

    @staticmethod
    def _record_boolean(record: tp.Mapping[str, JsonValue], field: str) -> bool:
        if field not in record:
            raise _InvalidDurableRecord(f"systemd execution record has no {field!r} flag")
        if not isinstance(value := record[field], bool):
            raise _InvalidDurableRecord(f"systemd execution record has a non-boolean {field!r} flag")
        return value

    @staticmethod
    def _set_status(record: JsonObject, status: ExecutionWorkloadStatus, message: str) -> None:
        previous = _known_status(record)
        record["status"], record["message"] = status.value, message
        if status is not ExecutionWorkloadStatus.INDETERMINATE:
            record.pop(_UNRECOVERABLE_INDETERMINATE_FIELD, None)
        now = _rc.utcnow()
        if status is ExecutionWorkloadStatus.RUNNING and record.get("started_at") is None:
            record["started_at"] = now
        if status in _rc.FINAL_STATES and previous not in _rc.FINAL_STATES:
            record["finished_at"] = now
        record["updated_at"] = now

    def _mark_indeterminate(self, record: JsonObject, message: str, *, recoverable: bool = True) -> None:
        current = _known_status(record)
        if current not in _rc.FINAL_STATES or (
            current is ExecutionWorkloadStatus.INDETERMINATE and _is_recoverable_indeterminate(record)
        ):
            self._set_status(record, ExecutionWorkloadStatus.INDETERMINATE, message)
            if not recoverable:
                record[_UNRECOVERABLE_INDETERMINATE_FIELD] = True

    def _secure_terminal_collection(
        self, record_path: Path, record: JsonObject, *, runtime_absent: bool = False, environment_consumed: bool = False
    ) -> None:
        _atomic_write_json(record_path, record)
        try:
            self._remove_environment_files(
                record, runtime_absent=runtime_absent, environment_consumed=environment_consumed
            )
            self._remove_setup_files(record, runtime_absent=runtime_absent)
            if (
                _known_status(record) in _rc.COLLECTABLE_STATES
                and record.get("unit_collected") is not True
                and (unit_name := _rc.nonempty_str(record, "unit_name")) is not None
            ):
                stop = self._run(("systemctl", "stop", "--no-pager", unit_name))
                reset = self._run(("systemctl", "reset-failed", "--no-pager", unit_name))
                if stop.returncode in {0, 4} and reset.returncode in {0, 4}:
                    record["unit_collected"] = True
                    record.pop("unit_collection_error", None)
                else:
                    record["unit_collection_error"] = redact_secret_material(
                        stop.stderr.strip() or reset.stderr.strip() or "systemd did not collect terminal unit"
                    )
        finally:
            _atomic_write_json(record_path, record)

    def _recover_latched_indeterminate_environment(self, record_path: Path, record: JsonObject) -> None:
        st: ExecutionWorkloadStatus | None = None
        if (runtime_obs := self._runtime_status(record)) is not None:
            st = runtime_obs[0]
        elif (unit_name := _rc.nonempty_str(record, "unit_name")) is not None:
            outcome, props, _ = self._show_unit(unit_name)
            if outcome == "missing":
                self._secure_terminal_collection(record_path, record, runtime_absent=True)
                return
            if outcome == "present" and props is not None:
                st = self._status_from_properties(record, props)[0]
        if st in _rc.TERMINAL_STATES or st is ExecutionWorkloadStatus.RUNNING:
            self._secure_terminal_collection(record_path, record, environment_consumed=True)
        else:
            _atomic_write_json(record_path, record)

    def _boot_changed(self, record: tp.Mapping[str, JsonValue]) -> bool:
        if (recorded := _rc.nonempty_str(record, "boot_id")) is None:
            return False
        try:
            current = self._boot_id_reader()
        except OSError:
            return False
        return isinstance(current, str) and bool(current) and current != recorded

    def _record_fields(
        self, spec: tp.Mapping[str, JsonValue], remote_id: str, environment: tp.Mapping[str, str]
    ) -> tp.Mapping[str, JsonValue]:
        return {}

    def _systemd_run_prefix(self, unit_name: str) -> tuple[str, ...]:
        return (
            "systemd-run",
            "--quiet",
            "--no-block",
            f"--unit={unit_name}",
            f"--description=Eyvan workload {unit_name}",
            "--service-type=exec",
            *(("--property=ExitType=cgroup",) if self._use_exit_type_cgroup else ()),
        )

    def _prepare_launch(self, record: tp.Mapping[str, JsonValue], spec: tp.Mapping[str, JsonValue]) -> None:
        remote_id = _rc.require_record_field(record, "remote_id", "systemd execution record has no remote ID")
        launch_env = self._resolved_launch_environment({**self._base_environment, **_environment(spec)})
        _with_cross_region_pythonpath(launch_env, _MULTIHOST_SITE_PATH)
        notice_path, receipt_path, _ = self._notice_file_paths(remote_id)
        launch_env.setdefault(RECLAIM_NOTICE_PATH_ENV, str(notice_path))
        launch_env.setdefault(CHECKPOINT_RECEIPT_PATH_ENV, str(receipt_path))
        _write_environment_file(self._environment_file_path(remote_id), launch_env, systemd=True)
        self._stage_setup_file(remote_id, spec)

    def _launch_command(
        self,
        unit_name: str,
        entrypoint: str,
        environment: tp.Mapping[str, str],
        *,
        record: tp.Mapping[str, JsonValue],
        spec: tp.Mapping[str, JsonValue],
    ) -> tuple[str, ...]:
        del environment
        remote_id = _rc.require_record_field(record, "remote_id", "systemd execution record has no remote ID")
        entrypoint = self._rewrite_staged_setup_entrypoint(entrypoint, remote_id)
        raw_grace = spec.get("stop_grace_s")
        props = (
            "--property=RemainAfterExit=yes",
            "--property=KillMode=control-group",
            *(
                (f"--property=TimeoutStopSec={int(raw_grace)}",)
                if not isinstance(raw_grace, bool) and isinstance(raw_grace, (int, float)) and raw_grace > 0
                else ()
            ),
            "--property=StandardOutput=journal",
            "--property=StandardError=journal",
            "--property=LimitMEMLOCK=infinity",
            "--property=LimitNOFILE=100000",
            "--property=NoNewPrivileges=yes",
            f"--property=EnvironmentFile={self._environment_file_path(remote_id)}",
            *((f"--property=User={self._workload_user}",) if self._workload_user is not None else ()),
            *((f"--property=Group={self._workload_group}",) if self._workload_group is not None else ()),
            *((f"--property=WorkingDirectory={self._workload_directory}",) if self._workload_directory else ()),
        )
        return (*self._systemd_run_prefix(unit_name), *props, "/bin/sh", "-c", _escape_systemd_exec_arg(entrypoint))

    def _runtime_status(self, record: JsonObject) -> tuple[ExecutionWorkloadStatus, str] | None:
        return None

    def _stop_runtime(self, record: tp.Mapping[str, JsonValue]) -> None:
        return None

    def _after_systemd_stop(self, record: tp.Mapping[str, JsonValue]) -> None:
        return None

    def _retire_terminal_runtime(self, record: tp.Mapping[str, JsonValue]) -> None:
        return None

    def _runtime_logs(self, record: tp.Mapping[str, JsonValue]) -> str | None:
        return None

    def _complete_retirement(self, record_path: Path, record: JsonObject) -> None:
        record["retire_cleanup_pending"] = True
        record.pop("retired", None)
        _atomic_write_json(record_path, record)
        try:
            self._retire_terminal_runtime(record)
            self._remove_environment_files(record)
            self._remove_setup_files(record)
        except Exception:
            _atomic_write_json(record_path, record)
            raise
        record.pop("retire_cleanup_pending", None)
        record["retired"] = True
        _atomic_write_json(record_path, record)

    def _check_existing_replay(
        self, record_path: Path, remote_id: str, context: MutationContext
    ) -> tuple[JsonObject | None, bool]:
        if (existing := _load_json(record_path)) is None:
            return None, False
        self._validate_fence(remote_id, existing, context)
        self._remove_environment_files(existing)
        self._remove_setup_files(existing)
        _atomic_write_json(record_path, existing)
        if existing.get("retire_cleanup_pending") is True:
            self._complete_retirement(record_path, existing)
        return existing, existing.get("retired") is not True

    def _fail_launch_and_cleanup(
        self, record_path: Path, record: JsonObject, message: str, remote_id: str, detail: str
    ) -> tp.NoReturn:
        self._set_status(record, ExecutionWorkloadStatus.FAILED, message)
        _atomic_write_json(record_path, record)
        try:
            self._remove_environment_files(record)
            self._remove_setup_files(record)
        finally:
            _atomic_write_json(record_path, record)
        raise RuntimeError(f"failed to launch systemd execution {remote_id!r}: {detail}") from None

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        """Launch one transient unit or return an owned durable replay."""
        remote_id, entrypoint, environment, metadata, workload_id = _rc.validate_submit_spec(
            spec, context, label="native-systemd", strict_names=True, forbid_newlines=True
        )
        secret_bearing = bool(secret_environment_keys(environment))
        durable_env = {k: v for k, v in environment.items() if not k.startswith("EYVAN_SECRET_")}
        record_path = self._record_path(remote_id)
        with self._lock(_record_lock_path(record_path)):
            if self._check_existing_replay(record_path, remote_id, context)[1]:
                return remote_id
        with ExitStack() as locks:
            if workload_id is not None:
                wl_path = self._workload_fence_path(workload_id)
                locks.enter_context(self._lock(_record_lock_path(wl_path)))
                _rc.claim_logical_workload_fence(
                    wl_path,
                    workload_id,
                    remote_id,
                    context,
                    load_fn=_load_json,
                    write_fn=_atomic_write_json,
                    retire_fn=self.retire,
                )
            locks.enter_context(self._lock(record_path.with_suffix(".retire-stop.lock")))
            locks.enter_context(self._lock(_record_lock_path(record_path)))
            existing, is_replay = self._check_existing_replay(record_path, remote_id, context)
            if is_replay:
                return remote_id
            unit_name = systemd_unit_name(remote_id)
            try:
                boot_id = self._boot_id_reader()
            except OSError:
                boot_id = None
            record_fields = dict(self._record_fields(spec, remote_id, durable_env))
            if conflicting := sorted(_PROTECTED_RECORD_FIELDS & set(record_fields)):
                raise ValueError(f"systemd runtime record fields must not replace lifecycle field {conflicting[0]!r}")
            if not isinstance(retire_keys := existing.get("retire_keys", {}) if existing is not None else {}, dict):
                raise RuntimeError("invalid systemd execution retirement keys")
            next_inc = _incarnation(existing) + 1 if existing is not None else 0
            record = _rc.make_initial_record(
                remote_id,
                "waiting for systemd transient service",
                context,
                entrypoint,
                durable_env,
                metadata,
                unit_name=unit_name,
                incarnation=next_inc,
                retire_keys={
                    k: v
                    for k, v in retire_keys.items()
                    if k != context.idempotency_key and type(v) is int and v > next_inc - _RETIRE_KEY_INCARNATION_WINDOW
                },
                secret_bearing=secret_bearing,
                exit_type_cgroup=self._use_exit_type_cgroup,
                boot_id=boot_id if isinstance(boot_id, str) and boot_id else None,
                **record_fields,
            )
            _atomic_write_json(record_path, record)
            try:
                self._prepare_launch(record, spec)
            except Exception as exc:
                detail = (
                    _OUTPUT_SUPPRESSED
                    if _record_secret_bearing(record)
                    else str(exc)
                    if isinstance(exc, SecretMaterializationError)
                    else "native runtime preparation failed"
                )
                self._fail_launch_and_cleanup(
                    record_path, record, f"failed to prepare native runtime: {detail}", remote_id, detail
                )
            try:
                cmd = self._launch_command(unit_name, entrypoint, durable_env, record=record, spec=spec)
            except Exception:
                detail = "native runtime launch command could not be constructed"
                self._fail_launch_and_cleanup(record_path, record, detail, remote_id, detail)
            if (result := self._run(cmd)).returncode == 0:
                return remote_id
            outcome, _, detail = self._show_unit(unit_name)
            launch_detail = _safe_detail(record, result.stderr.strip() or detail or "systemd-run failed")
            if outcome == "missing":
                self._fail_launch_and_cleanup(
                    record_path, record, f"failed to launch systemd service: {launch_detail}", remote_id, launch_detail
                )
            if outcome == "unavailable":
                self._mark_indeterminate(record, f"cannot determine whether systemd service launched: {launch_detail}")
                _atomic_write_json(record_path, record)
                raise RuntimeError(f"failed to launch systemd execution {remote_id!r}: {launch_detail}")
            record["updated_at"] = _rc.utcnow()
            _atomic_write_json(record_path, record)
            return remote_id

    def _record_invalid(
        self, record_path: Path, record: JsonObject, exc: Exception, *, secret_suppress: bool = False
    ) -> str:
        msg = (
            _OUTPUT_SUPPRESSED
            if (secret_suppress and _record_secret_bearing(record))
            else f"invalid durable record: {exc}"
        )
        self._set_status(record, ExecutionWorkloadStatus.INDETERMINATE, msg)
        _atomic_write_json(record_path, record)
        return msg

    def _apply_observed_status(
        self, remote_id: str, record: JsonObject, status: ExecutionWorkloadStatus, message: str
    ) -> bool:
        safe = _secret_safe_message(message, suppress_diagnostics=_record_secret_bearing(record))
        if status is ExecutionWorkloadStatus.INDETERMINATE:
            self._mark_indeterminate(record, safe)
        else:
            self._set_status(record, status, safe)
            if status in _rc.TERMINAL_STATES and not record.get("checkpoint_uri"):
                if receipt_uri := self.read_checkpoint_uri(remote_id):
                    record["checkpoint_uri"] = receipt_uri
        return status is ExecutionWorkloadStatus.RUNNING or status in _rc.TERMINAL_STATES

    def status(self, remote_id: str) -> ExecutionWorkloadObservation:
        """Return durable status, failing closed when runtime ownership is lost."""
        record_path = self._record_path(remote_id)
        with self._locked_record(record_path) as record:
            if record is None:
                return ExecutionWorkloadObservation(
                    remote_id, ExecutionWorkloadStatus.NOT_FOUND, "systemd execution is absent"
                )
            record["secret_bearing"] = _record_secret_bearing(record)
            try:
                durable = _durable_observation(remote_id, record)
            except _InvalidDurableRecord as exc:
                msg = self._record_invalid(record_path, record, exc, secret_suppress=True)
                return ExecutionWorkloadObservation(remote_id, ExecutionWorkloadStatus.INDETERMINATE, msg)
            if durable.status in _rc.TERMINAL_STATES:
                self._secure_terminal_collection(record_path, record)
                return durable
            if durable.status is ExecutionWorkloadStatus.INDETERMINATE and not _is_recoverable_indeterminate(record):
                try:
                    self._recover_latched_indeterminate_environment(record_path, record)
                except Exception:
                    _atomic_write_json(record_path, record)
                return durable
            if self._boot_changed(record):
                self._set_status(
                    record, ExecutionWorkloadStatus.LOST, "host boot ID changed; transient systemd service was lost"
                )
                self._secure_terminal_collection(record_path, record, runtime_absent=True)
                return _durable_observation(remote_id, record)

            runtime_absent = environment_consumed = False
            try:
                if (runtime_obs := self._runtime_status(record)) is not None:
                    environment_consumed = self._apply_observed_status(remote_id, record, *runtime_obs)
                    self._secure_terminal_collection(record_path, record, environment_consumed=environment_consumed)
                    return _durable_observation(remote_id, record)
                if (unit_name := _rc.nonempty_str(record, "unit_name")) is None:
                    self._mark_indeterminate(record, "systemd execution record has no unit name", recoverable=False)
                    _atomic_write_json(record_path, record)
                    return _durable_observation(remote_id, record)
                outcome, props, detail = self._show_unit(unit_name)
                if outcome == "missing":
                    self._mark_indeterminate(
                        record, "systemd service disappeared before a terminal state was recorded", recoverable=False
                    )
                    runtime_absent = True
                elif outcome == "unavailable" or props is None:
                    msg = (
                        _OUTPUT_SUPPRESSED
                        if _record_secret_bearing(record)
                        else f"cannot observe systemd service: {redact_secret_material(detail)}"
                    )
                    self._mark_indeterminate(record, msg)
                else:
                    environment_consumed = self._apply_observed_status(
                        remote_id, record, *self._status_from_properties(record, props)
                    )
            except _InvalidDurableRecord as exc:
                self._mark_indeterminate(
                    record,
                    _OUTPUT_SUPPRESSED if _record_secret_bearing(record) else f"invalid durable record: {exc}",
                    recoverable=False,
                )
            _atomic_write_json(record_path, record)
            self._secure_terminal_collection(
                record_path, record, runtime_absent=runtime_absent, environment_consumed=environment_consumed
            )
            return _durable_observation(remote_id, record)

    def stop(self, remote_id: str, context: MutationContext) -> None:
        with self._lock(self._record_path(remote_id).with_suffix(".retire-stop.lock")):
            self._stop_locked(remote_id, context)

    def _run_stop_stage(
        self,
        record_path: Path,
        record: tp.Mapping[str, JsonValue],
        remote_id: str,
        fn: tp.Callable[[], None],
        label: str,
    ) -> None:
        try:
            fn()
        except Exception as exc:
            detail = _safe_detail(record, str(exc))
            with self._locked_record(record_path) as current:
                if current is not None and _known_status(current) not in _rc.FINAL_STATES:
                    self._mark_indeterminate(current, f"{label}: {detail}")
                    _atomic_write_json(record_path, current)
            raise RuntimeError(f"{label} for {remote_id!r}: {detail}") from None

    def _stop_locked(self, remote_id: str, context: MutationContext) -> None:
        record_path = self._record_path(remote_id)
        with self._locked_record(record_path) as record:
            if record is None:
                return
            self._validate_fence(remote_id, record, context)
            try:
                durable = _durable_observation(remote_id, record)
            except _InvalidDurableRecord as exc:
                self._record_invalid(record_path, record, exc)
                raise RuntimeError(f"cannot safely stop ambiguous systemd execution {remote_id!r}") from exc
            if durable.status in _rc.TERMINAL_STATES:
                self._secure_terminal_collection(record_path, record)
                return
            if (unit_name := _rc.nonempty_str(record, "unit_name")) is None:
                self._mark_indeterminate(record, "systemd execution record has no unit name", recoverable=False)
                _atomic_write_json(record_path, record)
                raise RuntimeError(f"cannot safely stop ambiguous systemd execution {remote_id!r}")
            record.update(stop_requested=True, message="systemd stop requested by Eyvan", updated_at=_rc.utcnow())
            _atomic_write_json(record_path, record)

        self._run_stop_stage(
            record_path, record, remote_id, lambda: self._stop_runtime(record), "failed to stop native runtime"
        )
        result = self._run(("systemctl", "stop", "--no-pager", unit_name))
        self._run_stop_stage(
            record_path,
            record,
            remote_id,
            lambda: self._after_systemd_stop(record),
            "failed to finish native runtime stop",
        )
        with self._locked_record(record_path) as current:
            if current is not None and _known_status(current) is ExecutionWorkloadStatus.INDETERMINATE:
                current.pop(_UNRECOVERABLE_INDETERMINATE_FIELD, None)
                _atomic_write_json(record_path, current)

        observed = self.status(remote_id)
        runtime_gone = self._show_unit(unit_name)[0] == "missing"
        if result.returncode == 0 and runtime_gone and observed.status is ExecutionWorkloadStatus.INDETERMINATE:
            with self._locked_record(record_path) as current:
                if current is not None:
                    self._validate_fence(remote_id, current, context)
                    if _known_status(current) is ExecutionWorkloadStatus.INDETERMINATE:
                        self._set_status(
                            current, ExecutionWorkloadStatus.STOPPED, "systemd stop completed before collection"
                        )
                        _atomic_write_json(record_path, current)
                        self._secure_terminal_collection(record_path, current, runtime_absent=True)
        if observed.status is ExecutionWorkloadStatus.INDETERMINATE and not runtime_gone:
            raise RuntimeError(f"cannot safely verify that systemd execution {remote_id!r} stopped")
        if result.returncode != 0 and observed.status not in _rc.TERMINAL_STATES and not runtime_gone:
            detail = _safe_detail(record, result.stderr.strip() or "unknown systemd error")
            raise RuntimeError(f"systemctl stop failed for {remote_id!r}: {detail}")

    def notify_reclaim(
        self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int, context: MutationContext
    ) -> None:
        record_path = self._record_path(remote_id)
        notice_path, _, notice_mode = self._notice_file_paths(remote_id)
        with self._locked_record(record_path) as record:
            if record is None:
                return
            self._validate_fence(remote_id, record, context)
            if (
                _known_status(record) in _rc.TERMINAL_STATES
                or (unit_name := _rc.nonempty_str(record, "unit_name")) is None
            ):
                return
            _rc.atomic_write_text(
                notice_path,
                json.dumps(dict(notice), sort_keys=True, separators=(",", ":")),
                dir_mode=0o700 if notice_mode == 0o600 else 0o755,
                file_mode=notice_mode,
                fsync_dir=False,
                durable_cleanup=False,
            )
            record.update(
                reclaim_notified=True,
                stop_grace_s=max(int(grace_s), 1),
                message="systemd graceful reclaim notice delivered",
                updated_at=_rc.utcnow(),
            )
            _atomic_write_json(record_path, record)
        self._run(("systemctl", "kill", "--signal=SIGUSR1", "--kill-who=all", unit_name))

    def read_checkpoint_uri(self, remote_id: str) -> str | None:
        _, receipt_path, _ = self._notice_file_paths(remote_id)
        return _rc.read_checkpoint_uri_from_record_or_receipt(_load_json(self._record_path(remote_id)), receipt_path)

    def retire(self, remote_id: str, context: MutationContext) -> None:
        record_path = self._record_path(remote_id)
        with self._locked_record(record_path) as record:
            if record is None:
                return
            self._validate_fence(remote_id, record, context)
            incarnation, retire_keys = _incarnation(record), record.get("retire_keys", {})
            if not isinstance(retire_keys, dict):
                raise RuntimeError("invalid systemd execution retirement keys")
            if context.idempotency_key in retire_keys and retire_keys[context.idempotency_key] != incarnation:
                return
            retire_keys[context.idempotency_key] = incarnation
            record["retire_keys"] = retire_keys
            _atomic_write_json(record_path, record)

        timeout_s, poll_s = _rc.retire_poll_params()
        deadline = time.monotonic() + timeout_s
        while True:
            observed = self.status(remote_id)
            if observed.status in _rc.TERMINAL_STATES:
                with self._locked_record(record_path) as record:
                    if record is not None:
                        self._validate_fence(remote_id, record, context)
                        if (
                            _incarnation(record) == incarnation
                            and _known_status(record) in _rc.TERMINAL_STATES
                            and record.get("retired") is not True
                        ):
                            self._complete_retirement(record_path, record)
                return
            if observed.status is ExecutionWorkloadStatus.INDETERMINATE:
                with self._locked_record(record_path) as rec:
                    if rec is None or not _is_recoverable_indeterminate(rec):
                        raise RuntimeError(f"cannot safely retire ambiguous systemd execution {remote_id!r}")
            try:
                with self._lock(record_path.with_suffix(".retire-stop.lock")):
                    with self._locked_record(record_path) as current:
                        if current is None or _incarnation(current) != incarnation:
                            return
                        self._validate_fence(remote_id, current, context)
                    self._stop_locked(remote_id, context)
            except Exception:
                pass
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)

        with self._locked_record(record_path) as record:
            if record is not None:
                if _incarnation(record) != incarnation:
                    return
                if _known_status(record) not in _rc.FINAL_STATES:
                    self._mark_indeterminate(record, "systemd retirement timed out; workload ownership is ambiguous")
                    _atomic_write_json(record_path, record)
        raise RuntimeError(f"cannot safely retire systemd execution {remote_id!r} before its timeout")

    @staticmethod
    def _inherited_environment(source: tp.Mapping[str, JsonValue]) -> dict[str, str]:
        return (
            {k: v for k, v in raw.items() if isinstance(v, str)}
            if isinstance(raw := source.get("environment"), dict)
            else {}
        )

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        if not isinstance(hook, str) or not hook.strip():
            raise ValueError("native-systemd checkpoint hook must be non-empty")
        record_path = self._record_path(remote_id)
        with self._locked_record(record_path) as source:
            if source is None:
                raise RuntimeError(f"systemd execution {remote_id!r} is absent")
            self._validate_fence(remote_id, source, context)
            try:
                source_status = _durable_observation(remote_id, source).status
            except _InvalidDurableRecord as exc:
                self._record_invalid(record_path, source, exc)
                raise RuntimeError(f"cannot checkpoint ambiguous systemd execution {remote_id!r}") from exc
            if source_status is ExecutionWorkloadStatus.INDETERMINATE:
                raise RuntimeError(f"cannot checkpoint ambiguous systemd execution {remote_id!r}")
        source_env = self._inherited_environment(source)
        environment = _rc.strip_topology_keep_cross_region(source_env)
        if (rank := _checkpoint_rank(source_env)) is not None:
            environment["EYVAN_CHECKPOINT_RANK"] = str(rank)
        environment.update(
            EYVAN_SOURCE_JOB_ID=remote_id,
            EYVAN_CHECKPOINT_URI=_rank_checkpoint_uri(output_uri, rank),
            EYVAN_CHECKPOINT_BASE_URI=output_uri or "",
            EYVAN_PROFILE_URI=_rank_profile_uri(output_uri, rank),
        )
        return self.submit(_rc.build_checkpoint_spec(remote_id, hook, environment, context), context)

    def logs(self, remote_id: str) -> str:
        record, unit_name, _, _ = self._inspect_unit_record(remote_id)
        if record is None or unit_name is None:
            return ""
        if (runtime_logs := self._runtime_logs(record)) is not None:
            return redact_secret_material(runtime_logs)
        result = self._run(("journalctl", "--no-pager", "--output=cat", f"--unit={unit_name}"))
        if result.returncode != 0:
            raise SystemdLogsUnavailableError(unit_name, result.stderr.strip())
        return redact_secret_material(result.stdout)

    def exec_in_workload(self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float) -> JsonObject:
        if not (arguments := [str(part) for part in command]):
            raise ValueError("exec requires a command")
        if (source := self._read_locked_record(remote_id)) is None:
            raise RuntimeError(f"systemd execution {remote_id!r} is absent")
        unit_name = source.get("unit_name") if isinstance(source.get("unit_name"), str) else None
        if _record_secret_bearing(source):
            return {
                "remote_id": remote_id,
                "unit_name": unit_name,
                "command": [],
                "exit_code": None,
                "stdout": "",
                "stderr": "",
                "output_suppressed": True,
            }
        env = _rc.strip_topology_keep_cross_region(self._inherited_environment(source))
        env["EYVAN_SOURCE_JOB_ID"] = remote_id
        if cg := _rc.nonempty_str(source, "control_group"):
            env["EYVAN_SOURCE_CONTROL_GROUP"] = cg
        cmd = (
            "systemd-run",
            "--quiet",
            "--pipe",
            "--collect",
            "--wait",
            f"--property=RuntimeMaxSec={max(1, int(timeout_s))}",
            *(f"--setenv={name}={value}" for name, value in sorted(env.items())),
            "--",
            *(_escape_systemd_exec_arg(part) for part in arguments),
        )
        result = self._run(cmd)
        return {
            "remote_id": remote_id,
            "unit_name": unit_name,
            "command": tp.cast(list[JsonValue], arguments),
            "exit_code": result.returncode,
            "stdout": redact_secret_material(result.stdout),
            "stderr": redact_secret_material(result.stderr),
        }

    def log_page(self, remote_id: str, *, after: str = "", limit: int = 200) -> LogPage:
        _, unit_name, detail, _ = self._inspect_unit_record(remote_id)
        if unit_name is None:
            return LogPage(unavailable=True, detail=detail)
        bounded = max(1, limit)
        args: tuple[str, ...] = (
            "journalctl",
            "--no-pager",
            "--output=json",
            "--all",
            f"--unit={unit_name}",
            f"--lines={bounded}",
            *((f"--after-cursor={after}", "--lines=all") if after else ()),
        )
        result = (
            self._run(args)
            if self._custom_command_runner
            else _systemd_journal_runner(args, limit=bounded, timeout_s=self._command_timeout_s)
        )
        if result.returncode != 0:
            return LogPage(unavailable=True, detail=redact_secret_material(result.stderr.strip()) or "journalctl failed")
        return parse_journal_json(redact_secret_material("\n".join(result.stdout.splitlines()[:bounded])))

    def process_status(self, remote_id: str) -> JsonObject:
        _, unit_name, detail, suppressed = self._inspect_unit_record(remote_id)
        if unit_name is None:
            return {
                "remote_id": remote_id,
                "observed": False,
                "detail": detail,
                **({"output_suppressed": True} if suppressed else {}),
            }
        outcome, props, show_detail = self._show_unit(unit_name)
        if outcome != "present" or props is None:
            return {
                "remote_id": remote_id,
                "unit_name": unit_name,
                "observed": False,
                "detail": show_detail or f"systemd unit is {outcome}",
            }
        cg = props.get("ControlGroup", "")
        pids = self._cgroup_pids_reader(cg) if cg else None
        return {
            "remote_id": remote_id,
            "unit_name": unit_name,
            "observed": True,
            "active_state": props.get("ActiveState", ""),
            "sub_state": props.get("SubState", ""),
            "result": props.get("Result", ""),
            "main_pid": _optional_int(props.get("MainPID")),
            "exec_main_status": _optional_int(props.get("ExecMainStatus")),
            "control_group": cg,
            "pids": None if pids is None else list(pids),
            "process_count": None if pids is None else len(pids),
            "detail": redact_secret_material(show_detail),
        }


__all__ = (
    "SystemdCommandResult",
    "SystemdLogsUnavailableError",
    "SystemdTransientServiceExecutor",
    "systemd_unit_name",
)
