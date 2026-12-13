# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persistent single-host execution backend for Eyvan development cells."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import typing as tp
from contextlib import ExitStack
from pathlib import Path
from threading import RLock

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.drivers.base import ExecutionWorkloadObservation, ExecutionWorkloadStatus, MutationContext
from eyvan.storage import _region_guard
from eyvan.storage._region_guard import (
    CROSS_REGION_TRANSFER_BANNED_EXIT_CODE,
    CROSS_REGION_TRANSFER_BANNED_REASON,
)
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime._multihost_site import extract_cross_region_ban_marker
from eyvan.worker.runtime._runtime_common import TERMINAL_STATES as _TERMINAL_STATES
from eyvan.worker.runtime._runtime_common import utcnow as _utcnow
from eyvan.worker.runtime.log_records import LogPage, LogRecord
from eyvan.worker.runtime.preemption import CHECKPOINT_RECEIPT_PATH_ENV, RECLAIM_NOTICE_PATH_ENV

_LOCAL_LOG_CURSOR = re.compile(r"^b(0|[1-9][0-9]*)$")
_LOCAL_LOG_PAGE_MAX_BYTES = 8 * 1024 * 1024
_CROSS_REGION_BAN_LOG_TAIL_BYTES = 64 * 1024
_STARTUP_GRACE_S, _OWNER_ABSENCE_GRACE_S = 10.0, 1.0
_LOCAL_SITECUSTOMIZE_SOURCE = (
    "# Copyright (C) 2026 Erfan Zare Chavoshi\n# This file is part of Eyvan.\n#\n"
    "# SPDX-License-Identifier: AGPL-3.0-or-later\n\n"
    '"""Auto-arm Eyvan\'s cross-region GCS guard for native-local Python workloads."""\n\n'
    "from __future__ import annotations\n\nimport os\nimport sys\n\n"
    "_policy = (os.environ.get('EYVAN_CROSS_REGION_POLICY') or '').strip().lower()\n"
    "if _policy in {'warn', 'ban'}:\n"
    "    try:\n        import eyvan_region_guard\n"
    "    except Exception as _exc:\n        if _policy == 'ban':\n"
    "            sys.stderr.write(\n"
    "                'EYVAN_CROSS_REGION_TRANSFER_BANNED: cross-region guard module unavailable: '\n"
    "                f'{_exc}\\n'\n            )\n            sys.stderr.flush()\n"
    "            if (os.environ.get('EYVAN_CROSS_REGION_KILL') or '').strip().lower() in {'1', 'true', 'yes', 'on'}:\n"
    "                os._exit(95)\n            raise\n"
    "    else:\n        eyvan_region_guard.arm_cross_region_guard_from_environment()\n"
)


def _stage_local_region_guard_site(directory: Path) -> Path:
    guard_source = Path(_region_guard.__file__).resolve().read_text(encoding="utf-8")
    for dst, contents in (
        (directory / "eyvan_region_guard.py", guard_source),
        (directory / "sitecustomize.py", _LOCAL_SITECUSTOMIZE_SOURCE),
    ):
        try:
            if dst.is_file() and dst.read_text(encoding="utf-8") == contents:
                os.chmod(dst, 0o600)
                continue
        except OSError:
            pass
        _rc.atomic_write_text(dst, contents, fsync_dir=False, durable_cleanup=False)
    return directory


def _format_cross_region_ban_message(log_path: Path | None) -> str:
    detail: str | None = None
    if log_path is not None:
        try:
            with log_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - _CROSS_REGION_BAN_LOG_TAIL_BYTES))
                detail = extract_cross_region_ban_marker(stream.read().decode("utf-8", errors="replace"))
        except OSError:
            pass
    if detail:
        return f"{CROSS_REGION_TRANSFER_BANNED_REASON}: {detail}"
    return (
        f"{CROSS_REGION_TRANSFER_BANNED_REASON}: workload terminated with exit code "
        f"{CROSS_REGION_TRANSFER_BANNED_EXIT_CODE}"
    )


def _wait_until(predicate: tp.Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _atomic_write_json(path: Path, value: tp.Mapping[str, JsonValue]) -> None:
    _rc.atomic_write_text(
        path, json.dumps(value, sort_keys=True, separators=(",", ":")), fsync_dir=False, durable_cleanup=False
    )


def _load_json(path: Path) -> JsonObject | None:
    return _rc.load_json_object(path, label="local")


def _read_record(record_path: Path) -> JsonObject | None:
    with _rc.file_lock(_rc.record_lock_path(record_path), strict=False):
        return _load_json(record_path)


def _mutate_record(record_path: Path, mutation: tp.Callable[[JsonObject], tp.Any]) -> JsonObject | None:
    with _rc.file_lock(_rc.record_lock_path(record_path), strict=False):
        if (record := _load_json(record_path)) is None:
            return None
        mutation(record)
        record["updated_at"] = _utcnow()
        _atomic_write_json(record_path, record)
        return record


def _persisted_status(remote_id: str, record: tp.Mapping[str, JsonValue]) -> ExecutionWorkloadStatus:
    return _rc.parse_persisted_status(remote_id, record, label="local")


def _owner_active(owner_path: Path) -> bool:
    create_private_directory(owner_path.parent)
    fd = os.open(owner_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _ps_output(args: tuple[str, ...], *, timeout: float = 1.0) -> str | None:
    try:
        r = subprocess.run(("ps", *args), check=False, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _process_start_marker(pid: int) -> str | None:
    if pid <= 0:
        return None
    try:
        return f"proc:{Path(f'/proc/{pid}/stat').read_text(encoding='utf-8').rsplit(')', 1)[1].split()[19]}"
    except (FileNotFoundError, IndexError, OSError, ValueError):
        pass
    out = _ps_output(("-o", "lstart=", "-p", str(pid)))
    return f"ps:{marker}" if out is not None and (marker := out.strip()) else None


def _arguments_carry_token(arguments: tp.Sequence[bytes], expected: bytes) -> bool:
    return any(expected in argument for argument in arguments)


def _process_has_worker_token(pid: int, worker_token: str) -> bool:
    if pid <= 0 or not worker_token:
        return False
    try:
        return _arguments_carry_token(Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"), worker_token.encode())
    except OSError:
        pass
    out = _ps_output(("-ww", "-o", "command=", "-p", str(pid)))
    return out is not None and worker_token in out


def _unreaped_process_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split(maxsplit=1)[0] != "Z"
    except (FileNotFoundError, IndexError, OSError, ValueError):
        pass
    try:
        r = subprocess.run(("ps", "-o", "stat=", "-p", str(pid)), check=False, capture_output=True, text=True, timeout=1)
    except (OSError, subprocess.SubprocessError):
        return True
    state = r.stdout.strip()
    return r.returncode == 0 and bool(state) and not state.startswith("Z")


def _tracked_worker_process_group(record: tp.Mapping[str, JsonValue]) -> int | None:
    worker_pid, marker, token = (
        record.get("worker_pid"),
        _rc.nonempty_str(record, "worker_start_marker"),
        _rc.nonempty_str(record, "worker_token"),
    )
    if (
        not isinstance(worker_pid, int)
        or worker_pid <= 0
        or not marker
        or not token
        or _process_start_marker(worker_pid) != marker
        or not _process_has_worker_token(worker_pid, token)
    ):
        return None
    try:
        return worker_pid if os.getpgid(worker_pid) == worker_pid and os.getsid(worker_pid) == worker_pid else None
    except (PermissionError, ProcessLookupError):
        return None


def _group_has_live_members(process_group: int) -> bool:
    if (out := _ps_output(("-axo", "pgid=,stat="), timeout=2.0)) is None:
        raise RuntimeError("native-local process-group inspection failed")
    for line in out.splitlines():
        fields = line.split()
        if len(fields) != 2 or not fields[0].isdigit():
            raise RuntimeError("native-local process-group inspection was malformed")
        if int(fields[0]) == process_group and not fields[1].startswith("Z"):
            return True
    return False


def _quiesce_process_group(process_group: int, *, grace_s: float = 0.25) -> bool:
    if not _group_has_live_members(process_group):
        return True
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(process_group, sig)
        except (PermissionError, ProcessLookupError):
            return not _group_has_live_members(process_group)
        if _wait_until(lambda: not _group_has_live_members(process_group), wait_s):
            return True
    return not _group_has_live_members(process_group)


def _owned_command_group(record: tp.Mapping[str, JsonValue]) -> int | None:
    pid, marker, worker_pid = (
        record.get("command_pid"),
        _rc.nonempty_str(record, "command_start_marker"),
        record.get("worker_pid"),
    )
    if not isinstance(pid, int) or pid <= 0 or not marker or _process_start_marker(pid) != marker:
        return None
    try:
        return pid if os.getpgid(pid) == pid and os.getsid(pid) == worker_pid else None
    except (PermissionError, ProcessLookupError):
        return None


def _owned_session_command_group(record: tp.Mapping[str, JsonValue], session: int) -> int | None:
    group = record.get("command_pid")
    if not isinstance(group, int) or group <= 0 or record.get("worker_pid") != session:
        return None
    if (out := _ps_output(("-axo", "pid=,pgid=,stat="), timeout=2.0)) is None:
        raise RuntimeError("native-local process-group ownership inspection failed")
    for line in out.splitlines():
        fields = line.split()
        if len(fields) != 3 or not fields[0].isdigit() or not fields[1].isdigit():
            raise RuntimeError("native-local process-group ownership inspection was malformed")
        if int(fields[1]) != group or fields[2].startswith("Z"):
            continue
        try:
            if os.getpgid(int(fields[0])) == group and os.getsid(int(fields[0])) == session:
                return group
        except ProcessLookupError:
            continue
        return None
    return None


def _terminate_process_group(process_group: int, *, grace_s: float = 0.25) -> None:
    if process_group <= 0:
        return

    def _dead() -> bool:
        try:
            os.killpg(process_group, 0)
            return False
        except (PermissionError, ProcessLookupError):
            return True

    try:
        os.killpg(process_group, signal.SIGTERM)
    except (PermissionError, ProcessLookupError):
        return
    if not _wait_until(_dead, grace_s):
        try:
            os.killpg(process_group, signal.SIGKILL)
        except (PermissionError, ProcessLookupError):
            pass


def _terminate_tracked_worker(record: tp.Mapping[str, JsonValue], *, grace_s: float = 0.25) -> bool:
    if (pg := _tracked_worker_process_group(record)) is None:
        return False
    if (cmd_pg := _owned_command_group(record)) is not None:
        _quiesce_process_group(cmd_pg, grace_s=grace_s)
    _terminate_process_group(pg, grace_s=grace_s)
    return True


def _signal_tracked_worker(record: tp.Mapping[str, JsonValue], signal_number: int) -> bool:
    if (pg := _tracked_worker_process_group(record)) is None:
        return False
    if signal_number == signal.SIGKILL and record.get("command_pid") is not None:
        if (cmd_pg := _owned_command_group(record)) is None or not _quiesce_process_group(cmd_pg):
            return False
    try:
        (os.kill if "command_pid" in record else os.killpg)(pg, signal_number)
    except (PermissionError, ProcessLookupError):
        return False
    return True


def _trim_incomplete_utf8_tail(data: bytes) -> bytes:
    if not data:
        return data
    end, idx, cont = len(data), len(data) - 1, 0
    while idx >= 0 and cont < 3 and (data[idx] & 0xC0) == 0x80:
        idx, cont = idx - 1, cont + 1
    if idx < 0 or data[idx] < 0x80:
        return data
    lead = data[idx]
    expected = 2 if (lead & 0xE0) == 0xC0 else 3 if (lead & 0xF0) == 0xE0 else 4 if (lead & 0xF8) == 0xF0 else 0
    return data[:idx] if expected and end - idx < expected and idx > 0 else data


def _mark_record(
    record: JsonObject, status: ExecutionWorkloadStatus, message: str, *, finished: bool = False, **extra: JsonValue
) -> None:
    record["status"], record["message"] = status.value, message
    if finished:
        record["finished_at"] = _utcnow()
    record.update(extra)


class LocalProcessExecutor:
    """Run fenced workloads as durable, detached processes on one host."""

    def __init__(self, state_dir: str | os.PathLike[str] | None = None) -> None:
        self.state_dir = (
            Path(state_dir).expanduser()
            if state_dir is not None
            else _rc.default_runtime_dir("EYVAN_LOCAL_RUNTIME_DIR", "runtime")
        )
        self.jobs_dir, self.logs_dir = self.state_dir / "jobs", self.state_dir / "logs"
        self.owners_dir, self.workloads_dir, self.notices_dir = (
            self.state_dir / "owners",
            self.state_dir / "workloads",
            self.state_dir / "notices",
        )
        for directory in (
            self.state_dir,
            self.jobs_dir,
            self.logs_dir,
            self.owners_dir,
            self.workloads_dir,
            self.notices_dir,
        ):
            create_private_directory(directory)
            directory.chmod(0o700)
        self._lock = RLock()
        self._worker_processes: dict[str, subprocess.Popen[bytes]] = {}

    def _paths(self, remote_id: str) -> tuple[Path, Path, Path]:
        name = _rc.record_name(remote_id)
        return self.jobs_dir / f"{name}.json", self.logs_dir / f"{name}.log", self.owners_dir / f"{name}.lock"

    def _notice_paths(self, remote_id: str) -> tuple[Path, Path]:
        name = _rc.record_name(remote_id)
        return self.notices_dir / f"{name}.reclaim.json", self.notices_dir / f"{name}.checkpoint.json"

    def _release_worker_process(self, remote_id: str) -> None:
        if (proc := self._worker_processes.pop(remote_id, None)) is not None:
            proc.poll()

    def _owned_unreaped_worker(
        self, remote_id: str, record: tp.Mapping[str, JsonValue]
    ) -> subprocess.Popen[bytes] | None:
        proc, worker_pid = self._worker_processes.get(remote_id), record.get("worker_pid")
        return proc if proc is not None and isinstance(worker_pid, int) and proc.pid == worker_pid else None

    @staticmethod
    def _validate_fence(remote_id: str, record: tp.Mapping[str, JsonValue], context: MutationContext) -> None:
        _rc.validate_record_fence(remote_id, record, context, label="local")

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        remote_id, entrypoint, environment, metadata, workload_id = _rc.validate_submit_spec(
            spec, context, label="native-local"
        )
        record_path, log_path, owner_path = self._paths(remote_id)
        notice_path, receipt_path = self._notice_paths(remote_id)
        environment.setdefault(
            "EYVAN_RUNTIME_ENV_DIR", os.environ.get("EYVAN_RUNTIME_ENV_DIR") or str(self.state_dir / "runtime-envs")
        )
        environment.setdefault(
            "EYVAN_WORKSPACE_DIR", os.environ.get("EYVAN_WORKSPACE_DIR") or str(self.state_dir / "workspaces")
        )
        environment.setdefault(RECLAIM_NOTICE_PATH_ENV, str(notice_path))
        environment.setdefault(CHECKPOINT_RECEIPT_PATH_ENV, str(receipt_path))
        if (environment.get("EYVAN_CROSS_REGION_POLICY") or "").strip().lower() in {"warn", "ban"}:
            _rc.prepend_pythonpath(environment, str(_stage_local_region_guard_site(self.state_dir / "region-guard")))

        with self._lock, ExitStack() as publication_locks:
            if (existing := _read_record(record_path)) is not None:
                self._validate_fence(remote_id, existing, context)
            if workload_id is not None:
                wl_path = self.workloads_dir / f"{_rc.record_name(workload_id)}.json"
                publication_locks.enter_context(_rc.file_lock(_rc.record_lock_path(wl_path), strict=False))
                _rc.claim_logical_workload_fence(
                    wl_path,
                    workload_id,
                    remote_id,
                    context,
                    load_fn=_load_json,
                    write_fn=_atomic_write_json,
                    retire_fn=self.retire,
                )
            with _rc.file_lock(_rc.record_lock_path(record_path), strict=False):
                if (existing := _load_json(record_path)) is not None:
                    self._validate_fence(remote_id, existing, context)
                    return remote_id
                worker_token = secrets.token_urlsafe(24)
                record = _rc.make_initial_record(
                    remote_id,
                    "waiting for native-local worker",
                    context,
                    entrypoint,
                    environment,
                    metadata,
                    worker_token=worker_token,
                    log_path=str(log_path),
                    owner_path=str(owner_path),
                    group_quiescent=False,
                    notice_path=str(notice_path),
                    receipt_path=str(receipt_path),
                    reclaim_notified=False,
                    **dict.fromkeys(
                        (
                            "worker_pid",
                            "worker_start_marker",
                            "exit_code",
                            "command_pid",
                            "command_start_marker",
                            "stop_grace_s",
                            "checkpoint_uri",
                        )
                    ),
                )
                _atomic_write_json(record_path, record)
                worker_env = {
                    **{k: v for k, v in os.environ.items() if not k.startswith("EYVAN_")},
                    "PYTHONUNBUFFERED": "1",
                }
                cmd = (
                    sys.executable,
                    "-m",
                    "eyvan.worker.runtime.local_worker",
                    "--record",
                    str(record_path),
                    "--log",
                    str(log_path),
                    "--owner",
                    str(owner_path),
                    f"--worker-token={worker_token}",
                )
                try:
                    process = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        close_fds=True,
                        start_new_session=True,
                        env=worker_env,
                    )
                except BaseException as exc:
                    ts = _utcnow()
                    _mark_record(
                        record,
                        ExecutionWorkloadStatus.FAILED,
                        f"failed to launch native-local worker: {exc}",
                        finished_at=ts,
                        updated_at=ts,
                        group_quiescent=True,
                    )
                    _atomic_write_json(record_path, record)
                    raise
                record.update(
                    worker_pid=process.pid, worker_start_marker=_process_start_marker(process.pid), updated_at=_utcnow()
                )
                _atomic_write_json(record_path, record)
                self._worker_processes[remote_id] = process

        _wait_until(
            lambda: (
                _owner_active(owner_path)
                or (
                    (cur := _read_record(record_path)) is not None
                    and _persisted_status(remote_id, cur) in _TERMINAL_STATES
                )
            ),
            2.0,
        )
        return remote_id

    def _normalize_abandoned(self, remote_id: str, record_path: Path, owner_path: Path) -> JsonObject | None:
        if (record := _read_record(record_path)) is None:
            return None
        status = _persisted_status(remote_id, record)
        if status in _TERMINAL_STATES:
            if record.get("group_quiescent") is True:
                self._release_worker_process(remote_id)
                return record

            def _mark_unquiescent(c: JsonObject) -> None:
                if c.get("group_quiescent") is not True:
                    _mark_record(
                        c,
                        ExecutionWorkloadStatus.INDETERMINATE,
                        "native-local terminal record lacks process-group quiescence proof",
                    )

            return _mutate_record(record_path, _mark_unquiescent) or record
        if _owner_active(owner_path):
            return record
        owned_worker = self._owned_unreaped_worker(remote_id, record)
        if (
            status is ExecutionWorkloadStatus.PENDING
            and owned_worker is not None
            and (rc := owned_worker.poll()) is not None
        ):

            def _mark_early_exit(c: JsonObject) -> None:
                if _persisted_status(remote_id, c) is ExecutionWorkloadStatus.PENDING and c.get("started_at") is None:
                    _mark_record(
                        c,
                        ExecutionWorkloadStatus.FAILED,
                        f"native-local worker exited before recording readiness (exit code {rc})",
                        finished=True,
                        exit_code=rc,
                        group_quiescent=True,
                    )

            finalized = _mutate_record(record_path, _mark_early_exit) or record
            if _persisted_status(remote_id, finalized) in _TERMINAL_STATES:
                self._worker_processes.pop(remote_id, None)
            return finalized
        if _rc.elapsed_iso_seconds(record.get("owner_absent_at")) < _OWNER_ABSENCE_GRACE_S:
            return _mutate_record(record_path, lambda c: c.setdefault("owner_absent_at", _utcnow())) or record
        if (
            status is ExecutionWorkloadStatus.PENDING
            and _rc.elapsed_iso_seconds(record.get("created_at"), default=_STARTUP_GRACE_S) < _STARTUP_GRACE_S
        ) or (owned_worker is not None and _unreaped_process_is_running(owned_worker.pid)):
            return record
        quiescent = False
        if owned_worker is not None:
            cmd_pid = record.get("command_pid")
            cmd_group = _owned_command_group(record) or _owned_session_command_group(record, owned_worker.pid)
            if cmd_pid is None:
                quiescent = _quiesce_process_group(owned_worker.pid)
            elif cmd_group is not None:
                quiescent = _quiesce_process_group(cmd_group)
            elif isinstance(cmd_pid, int) and cmd_pid > 0:
                quiescent = not _group_has_live_members(cmd_pid)
            if quiescent:
                try:
                    owned_worker.wait(timeout=1)
                    self._worker_processes.pop(remote_id, None)
                except subprocess.TimeoutExpired:
                    quiescent = False

        def abandon(current: JsonObject) -> None:
            if _persisted_status(remote_id, current) in _TERMINAL_STATES:
                return
            stopped = bool(current.get("stop_requested"))
            _mark_record(
                current,
                (ExecutionWorkloadStatus.STOPPED if stopped else ExecutionWorkloadStatus.LOST)
                if quiescent
                else ExecutionWorkloadStatus.INDETERMINATE,
                ("native-local worker stopped" if stopped else "native-local worker crashed")
                if quiescent
                else "native-local worker ownership is ambiguous; workload was not signalled",
                finished=True,
                group_quiescent=quiescent,
            )

        return _mutate_record(record_path, abandon) or record

    def status(self, remote_id: str) -> ExecutionWorkloadObservation:
        record_path, log_path, owner_path = self._paths(remote_id)
        if (record := self._normalize_abandoned(remote_id, record_path, owner_path)) is None:
            return ExecutionWorkloadObservation(
                remote_id, ExecutionWorkloadStatus.NOT_FOUND, "local execution is absent"
            )
        status = _persisted_status(remote_id, record)
        if status in _TERMINAL_STATES:
            self._release_worker_process(remote_id)
        if not isinstance(message := record.get("message", ""), str):
            raise RuntimeError(f"local execution {remote_id!r} has a non-string persisted message")
        if (
            status is ExecutionWorkloadStatus.FAILED
            and record.get("exit_code") == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE
            and not message.startswith(f"{CROSS_REGION_TRANSFER_BANNED_REASON}:")
        ):
            raw_log = record.get("log_path")
            message = _format_cross_region_ban_message(
                Path(raw_log) if isinstance(raw_log, str) and raw_log.strip() else log_path
            )
        return ExecutionWorkloadObservation(remote_id, status, message)

    def _mutate_and_signal(
        self,
        remote_id: str,
        context: MutationContext,
        update: dict[str, JsonValue],
        sig: int,
        pre_hook: tp.Callable[[JsonObject], None] | None = None,
    ) -> None:
        record_path, _, owner_path = self._paths(remote_id)
        with self._lock:
            if (record := _read_record(record_path)) is None:
                return
            self._validate_fence(remote_id, record, context)
            if _persisted_status(remote_id, record) in _TERMINAL_STATES:
                return
            if pre_hook is not None:
                pre_hook(record)
            record = _mutate_record(record_path, lambda c: c.update(update)) or record
            if _owner_active(owner_path):
                _signal_tracked_worker(record, sig)

    def stop(self, remote_id: str, context: MutationContext) -> None:
        self._mutate_and_signal(
            remote_id, context, {"stop_requested": True, "message": "native-local stop requested"}, signal.SIGTERM
        )

    def notify_reclaim(
        self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int, context: MutationContext
    ) -> None:
        default_notice_path, _ = self._notice_paths(remote_id)
        self._mutate_and_signal(
            remote_id,
            context,
            {
                "stop_grace_s": float(max(grace_s, 1)),
                "reclaim_notified": True,
                "stop_requested": True,
                "message": "native-local graceful reclaim notice delivered",
            },
            getattr(signal, "SIGUSR1", signal.SIGTERM),
            pre_hook=lambda r: _atomic_write_json(
                Path(raw) if isinstance(raw := r.get("notice_path"), str) and raw.strip() else default_notice_path,
                notice,
            ),
        )

    def read_checkpoint_uri(self, remote_id: str) -> str | None:
        record_path, _, _ = self._paths(remote_id)
        _, default_receipt = self._notice_paths(remote_id)
        record = _read_record(record_path)
        raw = record.get("receipt_path") if record is not None else None
        return _rc.read_checkpoint_uri_from_record_or_receipt(
            record, Path(raw) if isinstance(raw, str) and raw.strip() else default_receipt
        )

    def retire(self, remote_id: str, context: MutationContext) -> None:
        record_path, _, owner_path = self._paths(remote_id)
        if (record := _read_record(record_path)) is None:
            return
        self._validate_fence(remote_id, record, context)
        self.stop(remote_id, context)
        timeout_s, poll_s = _rc.retire_poll_params(strict=True)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if (status := self.status(remote_id).status) in _TERMINAL_STATES:
                return
            if status is ExecutionWorkloadStatus.INDETERMINATE:
                break
            time.sleep(poll_s)
        if (current := _read_record(record_path)) is not None and _owner_active(owner_path):
            _signal_tracked_worker(current, signal.SIGKILL)
        _mutate_record(
            record_path,
            lambda v: (
                _mark_record(
                    v,
                    ExecutionWorkloadStatus.INDETERMINATE,
                    "native-local retirement timed out; workload ownership is ambiguous",
                    finished=True,
                    stop_requested=True,
                )
                if _persisted_status(remote_id, v) not in _TERMINAL_STATES
                else None
            ),
        )
        raise RuntimeError(f"cannot safely retire native-local execution {remote_id!r} before its timeout")

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        if not hook or not hook.strip():
            raise ValueError("native-local checkpoint hook must be non-empty")
        if (source := _read_record(self._paths(remote_id)[0])) is None:
            raise RuntimeError(f"local execution {remote_id!r} is absent")
        self._validate_fence(remote_id, source, context)
        return self.submit(
            _rc.build_checkpoint_spec(
                remote_id, hook, {"EYVAN_SOURCE_JOB_ID": remote_id, "EYVAN_CHECKPOINT_URI": output_uri or ""}, context
            ),
            context,
        )

    def logs(self, remote_id: str) -> str:
        try:
            return self._paths(remote_id)[1].read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def log_page(self, remote_id: str, *, after: str = "", limit: int = 200) -> LogPage:
        record_path, log_path, _ = self._paths(remote_id)
        if (record := _read_record(record_path)) is None:
            return LogPage(unavailable=True, detail="no durable execution record")
        if not after:
            offset = 0
        elif (match := _LOCAL_LOG_CURSOR.fullmatch(after)) is None:
            return LogPage(unavailable=True, detail=f"invalid local log cursor {after!r}")
        else:
            offset = int(match.group(1))
        pid = _rc.positive_int(record.get("command_pid"))
        is_terminal, max_lines = _persisted_status(remote_id, record) in _TERMINAL_STATES, max(1, limit)
        try:
            with log_path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if offset > size:
                    return LogPage(
                        unavailable=True, detail=f"local log cursor {after!r} exceeds log size ({size} bytes)"
                    )
                if offset == size:
                    return LogPage(records=(), next_cursor=after)
                stream.seek(offset)
                records: list[LogRecord] = []
                bytes_read = 0
                while len(records) < max_lines and bytes_read < _LOCAL_LOG_PAGE_MAX_BYTES:
                    if not (raw_line := stream.readline(_LOCAL_LOG_PAGE_MAX_BYTES - bytes_read)):
                        break
                    force_split = False
                    if not raw_line.endswith(b"\n"):
                        if offset + len(raw_line) >= size:
                            if not is_terminal:
                                break
                        elif records:
                            break
                        else:
                            peek = stream.read(2)
                            if raw_line.endswith(b"\r") and peek.startswith(b"\n"):
                                raw_line += b"\n"
                            elif peek.startswith((b"\r\n", b"\n")):
                                raw_line += b"\r\n" if peek.startswith(b"\r\n") else b"\n"
                            else:
                                raw_line = _trim_incomplete_utf8_tail(raw_line)
                                if raw_line.endswith(b"\r") and len(raw_line) > 1:
                                    raw_line = raw_line[:-1]
                                force_split = True
                    offset += len(raw_line)
                    bytes_read += len(raw_line)
                    if force_split:
                        stream.seek(offset)
                    records.append(
                        LogRecord(
                            raw_line.rstrip(b"\r\n").decode("utf-8", errors="replace"),
                            "stdout",
                            None,
                            f"b{offset}",
                            0,
                            pid,
                        )
                    )
                    if force_split:
                        break
        except FileNotFoundError:
            return (
                LogPage(unavailable=True, detail=f"local log cursor {after!r} exceeds log size (0 bytes)")
                if offset > 0
                else LogPage(records=(), next_cursor="")
            )
        except OSError as exc:
            return LogPage(unavailable=True, detail=f"cannot read local log: {exc}")
        return LogPage(records=tuple(records), next_cursor=records[-1].cursor if records else after)

    def process_status(self, remote_id: str) -> JsonObject:
        record_path, _, owner_path = self._paths(remote_id)
        if (record := _read_record(record_path)) is None:
            return {"remote_id": remote_id, "runtime": "native-local", "observed": False, "detail": "no record"}
        return {
            "remote_id": remote_id,
            "runtime": "native-local",
            "observed": True,
            "status": record.get("status"),
            "owner_active": _owner_active(owner_path),
            "main_pid": _rc.positive_int(record.get("command_pid")),
            "worker_pid": record.get("worker_pid"),
            "exit_code": record.get("exit_code"),
        }


__all__ = ("LocalProcessExecutor",)
