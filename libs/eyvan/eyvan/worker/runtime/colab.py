# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced single-host execution driver dispatching workloads over ``google-colab-cli``."""

from __future__ import annotations

import json
import os
import time
import typing as tp
from contextlib import ExitStack
from pathlib import Path
from threading import RLock

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    ExecutionWorkloadObservation,
    ExecutionWorkloadStatus,
    MutationContext,
)
from eyvan.capacity.providers.colab.cli import (
    ColabAuthMode,
    ColabCliRuntime,
    format_colab_endpoint,
    parse_colab_endpoint,
)
from eyvan.capacity.providers.colab.runner import (
    poll_remote_job,
    read_remote_checkpoint_uri,
    read_remote_logs,
    remote_job_dir,
    signal_remote_job,
    stage_and_launch_job,
)
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime._runtime_common import TERMINAL_STATES as _TERMINAL_STATES
from eyvan.worker.runtime._runtime_common import utcnow as _utcnow
from eyvan.worker.runtime.preemption import CHECKPOINT_RECEIPT_PATH_ENV, RECLAIM_NOTICE_PATH_ENV


def _atomic_write_json(path: Path, value: tp.Mapping[str, JsonValue]) -> None:
    _rc.atomic_write_text(
        path, json.dumps(value, sort_keys=True, separators=(",", ":")), fsync_dir=False, durable_cleanup=False
    )


def _load_json(path: Path) -> JsonObject | None:
    return _rc.load_json_object(path, label="colab-cli")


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
    return _rc.parse_persisted_status(remote_id, record, label="colab-cli")


def _default_colab_exec_state_dir() -> Path:
    if agent_state := os.getenv("EYVAN_AGENT_STATE_DIR"):
        return Path(agent_state).expanduser() / "colab-executions"
    return Path.home() / ".local" / "state" / "eyvan" / "colab-executions"


class ColabExecutionDriver:
    """``ExecutionDriver`` implementation backed by ``colab ssh`` / ``colab upload``."""

    def __init__(
        self,
        endpoint: str,
        *,
        state_dir: str | os.PathLike[str] | None = None,
        runtime: ColabCliRuntime | None = None,
        colab_bin: str | None = None,
        auth: ColabAuthMode = "oauth2",
        colab_state_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.session = parse_colab_endpoint(endpoint)
        self.endpoint = format_colab_endpoint(self.session)
        self.state_dir = Path(state_dir).expanduser() if state_dir is not None else _default_colab_exec_state_dir()
        self.records_dir = self.state_dir / "records"
        self.workloads_dir = self.state_dir / "workloads"
        self.runtime = (
            runtime
            if runtime is not None
            else ColabCliRuntime(
                colab_bin=colab_bin,
                auth=auth,
                state_dir=colab_state_dir if colab_state_dir is not None else self.state_dir / "colab-cli",
            )
        )
        self._lock = RLock()

    def _record_path(self, remote_id: str) -> Path:
        return self.records_dir / f"{_rc.record_name(remote_id)}.json"

    def _workload_fence_path(self, workload_id: str) -> Path:
        return self.workloads_dir / f"{_rc.record_name(workload_id)}.json"

    def _claim_logical_workload(self, workload_id: str, remote_id: str, context: MutationContext) -> None:
        _rc.claim_logical_workload_fence(
            self._workload_fence_path(workload_id),
            workload_id,
            remote_id,
            context,
            load_fn=_load_json,
            write_fn=_atomic_write_json,
            retire_fn=self.retire,
        )

    @staticmethod
    def _validate_fence(remote_id: str, record: tp.Mapping[str, JsonValue], context: MutationContext) -> None:
        _rc.validate_record_fence(remote_id, record, context, label="colab-cli")

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        remote_id, entrypoint, environment, metadata, workload_id = _rc.validate_submit_spec(
            spec, context, label="colab-cli"
        )
        record_path = self._record_path(remote_id)
        rdir = remote_job_dir(remote_id)
        environment.setdefault(RECLAIM_NOTICE_PATH_ENV, f"{rdir}/reclaim.notice.json")
        environment.setdefault(CHECKPOINT_RECEIPT_PATH_ENV, f"{rdir}/checkpoint.receipt.json")
        environment.setdefault("EYVAN_COLAB_SESSION", self.session)

        with self._lock, ExitStack() as publication_locks:
            if (existing := _read_record(record_path)) is not None:
                self._validate_fence(remote_id, existing, context)
                return remote_id
            if workload_id is not None:
                wl_path = self._workload_fence_path(workload_id)
                publication_locks.enter_context(_rc.file_lock(_rc.record_lock_path(wl_path), strict=False))
                self._claim_logical_workload(workload_id, remote_id, context)
            with _rc.file_lock(_rc.record_lock_path(record_path), strict=False):
                if (existing := _load_json(record_path)) is not None:
                    self._validate_fence(remote_id, existing, context)
                    return remote_id
                record = _rc.make_initial_record(
                    remote_id,
                    "launching colab-cli workload",
                    context,
                    entrypoint,
                    environment,
                    metadata,
                    colab_session=self.session,
                    remote_job_dir=rdir,
                    supervisor_pid=None,
                    child_pid=None,
                    child_pgid=None,
                    exit_code=None,
                    reclaim_notified=False,
                    checkpoint_uri=None,
                )
                _atomic_write_json(record_path, record)
                try:
                    launched = stage_and_launch_job(
                        self.runtime,
                        self.session,
                        job_dir=rdir,
                        shell_command=entrypoint,
                        env=environment,
                    )
                except BaseException as exc:
                    ts = _utcnow()
                    record.update(
                        {
                            "status": ExecutionWorkloadStatus.FAILED.value,
                            "message": f"failed to launch colab-cli workload: {exc}",
                            "finished_at": ts,
                            "updated_at": ts,
                        }
                    )
                    _atomic_write_json(record_path, record)
                    raise
                now = _utcnow()
                remote_status = str(launched.get("status") or "RUNNING").upper()
                mapped_status = (
                    ExecutionWorkloadStatus.SUCCEEDED
                    if remote_status == "SUCCEEDED"
                    else ExecutionWorkloadStatus.FAILED
                    if remote_status == "FAILED"
                    else ExecutionWorkloadStatus.STOPPED
                    if remote_status == "STOPPED"
                    else ExecutionWorkloadStatus.RUNNING
                )
                record.update(
                    {
                        "status": mapped_status.value,
                        "message": str(launched.get("message") or "colab-cli workload running"),
                        "started_at": now,
                        "updated_at": now,
                        "supervisor_pid": launched.get("supervisor_pid"),
                        "child_pid": launched.get("child_pid"),
                        "child_pgid": launched.get("child_pgid"),
                        "exit_code": launched.get("exit_code"),
                        "finished_at": now if mapped_status in _TERMINAL_STATES else None,
                    }
                )
                _atomic_write_json(record_path, record)
                return remote_id

    def status(self, remote_id: str) -> ExecutionWorkloadObservation:
        record_path = self._record_path(remote_id)
        if (record := _read_record(record_path)) is None:
            return ExecutionWorkloadObservation(
                remote_id, ExecutionWorkloadStatus.NOT_FOUND, "colab-cli execution is absent"
            )
        persisted = _persisted_status(remote_id, record)
        if persisted in _TERMINAL_STATES:
            return ExecutionWorkloadObservation(remote_id, persisted, str(record.get("message") or ""))

        rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
        try:
            polled = poll_remote_job(self.runtime, self.session, job_dir=rdir)
        except CapacityProviderError as exc:
            if exc.code is CapacityProviderFailureCode.PREEMPTED:
                lost_msg = f"Colab session {self.session!r} was preempted or disconnected: {exc.diagnostic}"
                _mutate_record(
                    record_path,
                    lambda c: c.update(
                        {
                            "status": ExecutionWorkloadStatus.LOST.value,
                            "message": lost_msg,
                            "finished_at": _utcnow(),
                        }
                    ),
                )
                return ExecutionWorkloadObservation(remote_id, ExecutionWorkloadStatus.LOST, lost_msg)
            return ExecutionWorkloadObservation(
                remote_id,
                ExecutionWorkloadStatus.INDETERMINATE,
                f"colab-cli status probe unavailable: {exc.diagnostic}",
            )

        raw_state_val = polled.get("state")
        raw_state: dict[str, tp.Any] = raw_state_val if isinstance(raw_state_val, dict) else {}
        remote_status = str(raw_state.get("status") or "PENDING").upper()
        alive = bool(polled.get("alive"))
        message = str(raw_state.get("message") or record.get("message") or "")
        exit_code = raw_state.get("exit_code")

        if remote_status == "SUCCEEDED":
            new_status = ExecutionWorkloadStatus.SUCCEEDED
        elif remote_status == "STOPPED":
            new_status = ExecutionWorkloadStatus.STOPPED
        elif remote_status == "FAILED":
            new_status = ExecutionWorkloadStatus.FAILED
        elif not alive and bool(polled.get("exists")):
            stopped = bool(record.get("stop_requested"))
            new_status = ExecutionWorkloadStatus.STOPPED if stopped else ExecutionWorkloadStatus.LOST
            message = "colab-cli workload stopped" if stopped else "colab-cli supervisor exited unexpectedly"
        else:
            new_status = (
                ExecutionWorkloadStatus.RUNNING if remote_status == "RUNNING" else ExecutionWorkloadStatus.PENDING
            )

        _mutate_record(
            record_path,
            lambda c: c.update(
                {
                    "status": new_status.value,
                    "message": message,
                    "supervisor_pid": raw_state.get("supervisor_pid", c.get("supervisor_pid")),
                    "child_pid": raw_state.get("child_pid", c.get("child_pid")),
                    "child_pgid": raw_state.get("child_pgid", c.get("child_pgid")),
                    "exit_code": exit_code if exit_code is not None else c.get("exit_code"),
                    "finished_at": _utcnow() if new_status in _TERMINAL_STATES else c.get("finished_at"),
                }
            ),
        )
        return ExecutionWorkloadObservation(remote_id, new_status, message)

    def stop(self, remote_id: str, context: MutationContext) -> None:
        record_path = self._record_path(remote_id)
        with self._lock:
            if (record := _read_record(record_path)) is None:
                return
            self._validate_fence(remote_id, record, context)
            if _persisted_status(remote_id, record) in _TERMINAL_STATES:
                return
            rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
            _mutate_record(
                record_path,
                lambda c: c.update({"stop_requested": True, "message": "colab-cli stop requested"}),
            )
            try:
                signal_remote_job(self.runtime, self.session, job_dir=rdir, sig_name="TERM")
            except CapacityProviderError:
                pass

    def notify_reclaim(
        self, remote_id: str, *, notice: tp.Mapping[str, JsonValue], grace_s: int, context: MutationContext
    ) -> None:
        del grace_s
        record_path = self._record_path(remote_id)
        with self._lock:
            if (record := _read_record(record_path)) is None:
                return
            self._validate_fence(remote_id, record, context)
            if _persisted_status(remote_id, record) in _TERMINAL_STATES:
                return
            rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
            _mutate_record(
                record_path,
                lambda c: c.update(
                    {
                        "reclaim_notified": True,
                        "stop_requested": True,
                        "message": "colab-cli graceful reclaim notice delivered",
                    }
                ),
            )
            try:
                signal_remote_job(self.runtime, self.session, job_dir=rdir, sig_name="USR1", notice=notice)
            except CapacityProviderError:
                pass

    def read_checkpoint_uri(self, remote_id: str) -> str | None:
        record = _read_record(self._record_path(remote_id))
        if record is None:
            return None
        if isinstance(cached := record.get("checkpoint_uri"), str) and cached.strip():
            return cached.strip()
        rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
        try:
            uri = read_remote_checkpoint_uri(self.runtime, self.session, job_dir=rdir)
        except CapacityProviderError:
            return None
        if uri is not None:
            _mutate_record(self._record_path(remote_id), lambda c: c.update({"checkpoint_uri": uri}))
        return uri

    def retire(self, remote_id: str, context: MutationContext) -> None:
        record_path = self._record_path(remote_id)
        if (record := _read_record(record_path)) is None:
            return
        self._validate_fence(remote_id, record, context)
        self.stop(remote_id, context)
        timeout_s, poll_s = _rc.retire_poll_params(strict=False)
        deadline = time.monotonic() + min(timeout_s, 15.0)
        while time.monotonic() < deadline:
            obs = self.status(remote_id)
            if obs.status in _TERMINAL_STATES:
                return
            if obs.status is ExecutionWorkloadStatus.INDETERMINATE:
                break
            time.sleep(min(poll_s, 0.2))
        rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
        try:
            signal_remote_job(self.runtime, self.session, job_dir=rdir, sig_name="KILL")
        except CapacityProviderError:
            pass
        if self.status(remote_id).status in _TERMINAL_STATES:
            return
        _mutate_record(
            record_path,
            lambda c: c.update(
                {
                    "status": ExecutionWorkloadStatus.INDETERMINATE.value,
                    "message": "colab-cli retirement timed out",
                    "finished_at": _utcnow(),
                }
            ),
        )
        raise RuntimeError(f"cannot safely retire colab-cli execution {remote_id!r} before its timeout")

    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str:
        if not hook or not hook.strip():
            raise ValueError("colab-cli checkpoint hook must be non-empty")
        if (source := _read_record(self._record_path(remote_id))) is None:
            raise RuntimeError(f"colab-cli execution {remote_id!r} is absent")
        self._validate_fence(remote_id, source, context)
        return self.submit(
            _rc.build_checkpoint_spec(
                remote_id,
                hook,
                {"EYVAN_SOURCE_JOB_ID": remote_id, "EYVAN_CHECKPOINT_URI": output_uri or ""},
                context,
            ),
            context,
        )

    def logs(self, remote_id: str) -> str:
        record = _read_record(self._record_path(remote_id))
        if record is None:
            return ""
        rdir = str(record.get("remote_job_dir") or remote_job_dir(remote_id))
        try:
            return read_remote_logs(self.runtime, self.session, job_dir=rdir)
        except CapacityProviderError:
            return ""

    def process_status(self, remote_id: str) -> JsonObject:
        record = _read_record(self._record_path(remote_id))
        if record is None:
            return {"remote_id": remote_id, "runtime": "colab-cli", "observed": False, "detail": "no record"}
        return {
            "remote_id": remote_id,
            "runtime": "colab-cli",
            "observed": True,
            "status": record.get("status"),
            "colab_session": record.get("colab_session"),
            "main_pid": _rc.positive_int(record.get("child_pid")),
            "supervisor_pid": _rc.positive_int(record.get("supervisor_pid")),
            "exit_code": record.get("exit_code"),
        }

    def close(self) -> None:
        return None


__all__ = ("ColabExecutionDriver",)
