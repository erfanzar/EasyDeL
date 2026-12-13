# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detached worker used by the Eyvan native-local execution backend."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import shlex
import signal
import subprocess
import sys
import time
import typing as tp
from pathlib import Path
from types import FrameType

from eyvan._internal.json_types import JsonObject
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.storage._region_guard import CROSS_REGION_TRANSFER_BANNED_EXIT_CODE
from eyvan.worker.runtime._runtime_common import read_checkpoint_uri_from_record_or_receipt
from eyvan.worker.runtime.local_process import (
    _format_cross_region_ban_message,
    _group_has_live_members,
    _mark_record,
    _mutate_record,
    _process_start_marker,
    _quiesce_process_group,
    _read_record,
    _unreaped_process_is_running,
    _utcnow,
    _wait_until,
)

_STOP_GRACE_S = 30.0


def _resolve_stop_grace_s(record_path: Path, *, default: float = _STOP_GRACE_S) -> float:
    raw = current.get("stop_grace_s") if (current := _read_record(record_path)) is not None else None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return float(raw) if math.isfinite(float(raw)) and float(raw) > 0 else default


def _run(record_path: Path, log_path: Path, owner_path: Path, worker_token: str) -> int:
    create_private_directory(owner_path.parent)
    owner_fd = os.open(owner_path, os.O_CREAT | os.O_RDWR, 0o600)
    os.fchmod(owner_fd, 0o600)
    fcntl.flock(owner_fd, fcntl.LOCK_EX)
    child: subprocess.Popen[bytes] | None = None
    command_quiescent = stop_requested = reclaim_signaled = escalated_stop = False

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested, reclaim_signaled, escalated_stop
        stop_requested = True
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is not None and signum == sigusr1:
            reclaim_signaled, forward_sig = True, sigusr1
        else:
            if reclaim_signaled:
                escalated_stop = True
            forward_sig = signal.SIGTERM
        if child is not None and not command_quiescent:
            try:
                os.killpg(child.pid, forward_sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                if _group_has_live_members(child.pid):
                    raise

    for sig in (signal.SIGTERM, signal.SIGINT, *((signal.SIGUSR1,) if hasattr(signal, "SIGUSR1") else ())):
        signal.signal(sig, request_stop)
    try:
        record: JsonObject | None = None

        def _ready() -> bool:
            nonlocal record
            cand = _read_record(record_path)
            if cand is not None and cand.get("worker_pid") == os.getpid() and cand.get("worker_token") == worker_token:
                record = cand
                return True
            return False

        if not _wait_until(_ready, 10.0) or record is None:
            return 2
        if bool(record.get("stop_requested")):
            stop_requested = True
            _mutate_record(
                record_path,
                lambda c: _mark_record(
                    c,
                    ExecutionWorkloadStatus.STOPPED,
                    "native-local worker stopped before command launch",
                    finished=True,
                    exit_code=None,
                    group_quiescent=True,
                ),
            )
            return 0

        entrypoint, environment = record.get("entrypoint"), record.get("environment") or {}
        if not isinstance(entrypoint, str) or not isinstance(environment, dict):
            raise RuntimeError("native-local execution record has an invalid command or environment")
        if entrypoint.startswith("python "):
            entrypoint = shlex.quote(sys.executable) + entrypoint[len("python") :]

        _mutate_record(
            record_path,
            lambda c: _mark_record(
                c, ExecutionWorkloadStatus.RUNNING, "native-local command is running", started_at=_utcnow()
            ),
        )
        create_private_directory(log_path.parent)
        log_fd = os.open(log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        os.fchmod(log_fd, 0o600)
        with os.fdopen(log_fd, "ab", buffering=0) as log:
            child_env = {
                **{k: v for k, v in os.environ.items() if not k.startswith("EYVAN_")},
                **{str(k): str(v) for k, v in environment.items()},
            }
            gate_read, gate_write = os.pipe()
            try:
                child = subprocess.Popen(
                    (
                        "/bin/sh",
                        "-c",
                        'IFS= read -r permit && [ "$permit" = launch ] && exec </dev/null && exec /bin/sh -lc "$1"',
                        "eyvan-local-launch",
                        entrypoint,
                    ),
                    stdin=gate_read,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                    process_group=0,
                    env=child_env,
                )
                if (marker := _process_start_marker(child.pid)) is None:
                    raise RuntimeError("native-local command identity could not be established")

                def command_owned(current: JsonObject) -> None:
                    if current.get("worker_token") != worker_token or current.get("worker_pid") != os.getpid():
                        raise RuntimeError("native-local worker ownership changed before launch")
                    current["command_pid"], current["command_start_marker"] = child.pid, marker

                if (published := _mutate_record(record_path, command_owned)) is None:
                    raise RuntimeError("native-local execution disappeared before command launch")
                stop_requested = stop_requested or bool(published.get("stop_requested"))
                if not stop_requested:
                    os.write(gate_write, b"launch\n")
            finally:
                os.close(gate_read)
                os.close(gate_write)
            if stop_requested:
                request_stop(getattr(signal, "SIGUSR1", signal.SIGTERM) if reclaim_signaled else signal.SIGTERM, None)
            stop_deadline = time.monotonic() + _resolve_stop_grace_s(record_path) if stop_requested else None
            while _unreaped_process_is_running(child.pid):
                if stop_requested:
                    if stop_deadline is None:
                        stop_deadline = time.monotonic() + _resolve_stop_grace_s(record_path)
                    elif escalated_stop:
                        stop_deadline = min(stop_deadline, time.monotonic() + 2.0)
                        escalated_stop = False
                    if time.monotonic() >= stop_deadline:
                        break
                time.sleep(0.05)
            if not _quiesce_process_group(child.pid):
                raise RuntimeError("native-local command group did not quiesce")
            command_quiescent = True
            exit_code = child.wait()

        raw_rp = record.get("receipt_path")
        acknowledged_uri = (
            read_checkpoint_uri_from_record_or_receipt(None, Path(raw_rp))
            if isinstance(raw_rp, str) and raw_rp.strip()
            else None
        )

        def finished(current: JsonObject) -> None:
            stopped = stop_requested or reclaim_signaled or bool(current.get("stop_requested"))
            status = (
                ExecutionWorkloadStatus.STOPPED
                if stopped
                else ExecutionWorkloadStatus.SUCCEEDED
                if exit_code == 0
                else ExecutionWorkloadStatus.FAILED
            )
            msg = (
                "native-local command was stopped"
                if stopped
                else "native-local command completed"
                if exit_code == 0
                else _format_cross_region_ban_message(log_path)
                if exit_code == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE
                else f"native-local command exited with code {exit_code}"
            )
            _mark_record(
                current,
                status,
                msg,
                finished=True,
                exit_code=exit_code,
                group_quiescent=True,
                **({"checkpoint_uri": acknowledged_uri} if acknowledged_uri is not None else {}),
            )

        _mutate_record(record_path, finished)
        return 0
    except BaseException as exc:
        failure_message = str(exc)
        quiescent = child is None or command_quiescent
        if child is not None and not command_quiescent:
            try:
                quiescent = _quiesce_process_group(child.pid)
                if quiescent:
                    child.wait()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                quiescent = False
        _mutate_record(
            record_path,
            lambda c: _mark_record(
                c,
                ExecutionWorkloadStatus.FAILED if quiescent else ExecutionWorkloadStatus.INDETERMINATE,
                f"native-local worker failed: {failure_message}",
                finished=True,
                group_quiescent=quiescent,
            ),
        )
        return 1
    finally:
        fcntl.flock(owner_fd, fcntl.LOCK_UN)
        os.close(owner_fd)


def main(argv: tp.Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Eyvan native-local workload")
    for flag, kw in (
        ("--record", {"type": Path, "required": True}),
        ("--log", {"type": Path, "required": True}),
        ("--owner", {"type": Path, "required": True}),
        ("--worker-token", {"required": True}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    return _run(args.record, args.log, args.owner, args.worker_token)


if __name__ == "__main__":
    raise SystemExit(main())
