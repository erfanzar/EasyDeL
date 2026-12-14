# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct Google Colab CLI SDK execution backend (zero control-plane server required)."""

from __future__ import annotations

import atexit
import logging
import tempfile
import threading
import time
import typing as tp
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers.colab.cli import ColabCliRuntime, ColabCommandRunner, format_colab_endpoint
from eyvan.capacity.providers.colab.runner import (
    callable_runner_source,
    ensure_colab_python_env,
    poll_remote_job,
    read_remote_logs,
    remote_job_dir,
    signal_remote_job,
    stage_and_launch_job,
)
from eyvan.records import CommandExecution, WorkloadDefinition, WorkloadRecord, WorkloadState
from eyvan.sdk.client.jobs import ColabConfig, EyvanJob, JobCompletion
from eyvan.worker.runtime.callable_protocol import CallableArtifact, load_result

if tp.TYPE_CHECKING:
    from eyvan._internal.workspace import WorkspaceArchive

logger = logging.getLogger(__name__)
R = tp.TypeVar("R")

_MAX_TRACKED_FINISHED_JOBS = 256
_ACTIVE_EPHEMERAL_LOCK = threading.RLock()
_ACTIVE_EPHEMERAL_SESSIONS: dict[str, tuple[ColabCliRuntime, str]] = {}


def _register_ephemeral_session(job_id: str, runtime: ColabCliRuntime, session: str) -> None:
    with _ACTIVE_EPHEMERAL_LOCK:
        _ACTIVE_EPHEMERAL_SESSIONS[job_id] = (runtime, session)


def _unregister_ephemeral_session(job_id: str) -> tuple[ColabCliRuntime, str] | None:
    with _ACTIVE_EPHEMERAL_LOCK:
        return _ACTIVE_EPHEMERAL_SESSIONS.pop(job_id, None)


def _cleanup_all_ephemeral_sessions() -> None:
    with _ACTIVE_EPHEMERAL_LOCK:
        entries = list(_ACTIVE_EPHEMERAL_SESSIONS.values())
        _ACTIVE_EPHEMERAL_SESSIONS.clear()
    for runtime, session in entries:
        try:
            runtime.stop_session(session, missing_ok=True, timeout_s=15.0)
        except Exception:
            logger.debug("best-effort atexit teardown failed for Colab session %r", session, exc_info=True)


atexit.register(_cleanup_all_ephemeral_sessions)


@dataclass
class _ColabJobEntry:
    job_id: str
    callable_name: str
    session: str
    remote_dir: str
    remote_result_path: str
    runtime: ColabCliRuntime
    teardown_on_exit: bool
    poll_interval_s: float
    signing_key: bytes | None
    state: WorkloadState = WorkloadState.RUNNING
    message: str | None = None
    cached_logs: str | None = None
    result_bytes: bytes | None = None
    torn_down: bool = False


class DirectColabJobBackend:
    """In-process ``JobBackend`` driving one or more direct ``google-colab-cli`` jobs."""

    def __init__(self, *, max_finished_jobs: int = _MAX_TRACKED_FINISHED_JOBS) -> None:
        if max_finished_jobs < 1:
            raise ValueError("max_finished_jobs must be positive")
        self._max_finished_jobs = max_finished_jobs
        self._lock = threading.RLock()
        self._active: dict[str, _ColabJobEntry] = {}
        self._finished: OrderedDict[str, _ColabJobEntry] = OrderedDict()

    def register(self, entry: _ColabJobEntry) -> None:
        with self._lock:
            self._active[entry.job_id] = entry
        if entry.teardown_on_exit:
            _register_ephemeral_session(entry.job_id, entry.runtime, entry.session)

    def _get(self, job_id: str) -> _ColabJobEntry:
        with self._lock:
            if (entry := self._active.get(job_id)) is not None:
                return entry
            if (entry := self._finished.get(job_id)) is not None:
                return entry
        raise KeyError(f"unknown direct Colab job {job_id!r}")

    def _finalize(
        self,
        entry: _ColabJobEntry,
        *,
        state: WorkloadState,
        message: str | None,
        fetch_result: bool,
    ) -> None:
        if entry.torn_down:
            return
        if entry.cached_logs is None:
            try:
                entry.cached_logs = read_remote_logs(entry.runtime, entry.session, job_dir=entry.remote_dir)
            except Exception:
                entry.cached_logs = ""
        if fetch_result and entry.result_bytes is None:
            try:
                with tempfile.TemporaryDirectory(prefix="eyvan-colab-res-") as tmp_dir:
                    local_res = Path(tmp_dir) / "result.bin"
                    entry.runtime.download(entry.session, entry.remote_result_path, local_res)
                    entry.result_bytes = local_res.read_bytes()
            except Exception as exc:
                state = WorkloadState.FAILED
                message = f"failed to download Colab callable result: {exc}"
        entry.state = state
        entry.message = message
        self._teardown_session(entry)
        with self._lock:
            self._active.pop(entry.job_id, None)
            self._finished[entry.job_id] = entry
            self._finished.move_to_end(entry.job_id)
            while len(self._finished) > self._max_finished_jobs:
                self._finished.popitem(last=False)

    def _teardown_session(self, entry: _ColabJobEntry) -> None:
        if entry.torn_down:
            return
        entry.torn_down = True
        _unregister_ephemeral_session(entry.job_id)
        if entry.teardown_on_exit:
            try:
                entry.runtime.stop_session(entry.session, missing_ok=True)
            except Exception:
                logger.warning("failed to stop ephemeral Colab session %r", entry.session, exc_info=True)

    def _refresh(self, entry: _ColabJobEntry) -> _ColabJobEntry:
        if entry.state in {WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED}:
            return entry
        try:
            polled = poll_remote_job(entry.runtime, entry.session, job_dir=entry.remote_dir)
        except CapacityProviderError as exc:
            if exc.code is CapacityProviderFailureCode.PREEMPTED:
                self._finalize(
                    entry,
                    state=WorkloadState.FAILED,
                    message=f"Colab session {entry.session!r} was preempted or disconnected: {exc.diagnostic}",
                    fetch_result=False,
                )
                return entry
            raise
        raw_state_val = polled.get("state")
        raw_state: dict[str, tp.Any] = raw_state_val if isinstance(raw_state_val, dict) else {}
        remote_status = str(raw_state.get("status") or "PENDING").upper()
        alive = bool(polled.get("alive"))
        message = raw_state.get("message")
        msg_str = str(message) if isinstance(message, str) and message else None
        if remote_status == "SUCCEEDED":
            self._finalize(entry, state=WorkloadState.SUCCEEDED, message=msg_str, fetch_result=True)
        elif remote_status == "STOPPED":
            self._finalize(
                entry, state=WorkloadState.CANCELLED, message=msg_str or "Colab job stopped", fetch_result=False
            )
        elif remote_status == "FAILED":
            err = polled.get("error")
            if isinstance(err, dict) and isinstance(err.get("type"), str):
                err_msg = str(err.get("message") or "")
                msg_str = f"{err['type']}: {err_msg}" if err_msg else str(err["type"])
            self._finalize(
                entry,
                state=WorkloadState.FAILED,
                message=msg_str or "Colab callable failed",
                fetch_result=False,
            )
        elif not alive and bool(polled.get("exists")):
            self._finalize(
                entry,
                state=WorkloadState.FAILED,
                message="Colab job supervisor exited unexpectedly before recording completion",
                fetch_result=False,
            )
        else:
            entry.state = WorkloadState.RUNNING if remote_status == "RUNNING" else WorkloadState.PENDING
        return entry

    def wait(self, job_id: str, timeout: float | None = None) -> JobCompletion:
        entry = self._get(job_id)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            entry = self._refresh(entry)
            if entry.state in {WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED}:
                return JobCompletion(
                    state=entry.state,
                    succeeded=entry.state is WorkloadState.SUCCEEDED,
                    message=entry.message,
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Colab job {job_id!r} did not finish within {timeout}s (state={entry.state.value})")
            sleep_s = entry.poll_interval_s
            if deadline is not None:
                sleep_s = min(sleep_s, max(0.01, deadline - time.monotonic()))
            time.sleep(sleep_s)

    def status(self, job_id: str) -> WorkloadState:
        return self._refresh(self._get(job_id)).state

    def logs(self, job_id: str) -> str:
        entry = self._get(job_id)
        if entry.cached_logs is not None:
            return entry.cached_logs
        try:
            return read_remote_logs(entry.runtime, entry.session, job_dir=entry.remote_dir)
        except CapacityProviderError:
            return entry.cached_logs or ""

    def cancel(self, job_id: str) -> WorkloadRecord:
        entry = self._get(job_id)
        if entry.state not in {WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED}:
            try:
                signal_remote_job(entry.runtime, entry.session, job_dir=entry.remote_dir, sig_name="TERM")
            except CapacityProviderError:
                pass
            self._finalize(
                entry,
                state=WorkloadState.CANCELLED,
                message="Colab job cancelled by caller",
                fetch_result=False,
            )
        return WorkloadRecord(
            id=entry.job_id,
            org_id="colab-direct",
            project_id="colab-direct",
            created_by="colab-cli",
            state=entry.state,
            spec=WorkloadDefinition(
                name=entry.callable_name[:200],
                execution=CommandExecution(command=f"colab://{entry.session}"),
            ),
        )

    def read_result(self, job_id: str) -> object:
        entry = self._get(job_id)
        if entry.result_bytes is None:
            raise RuntimeError(f"Colab job {job_id!r} has no downloaded result artifact")
        return load_result(entry.result_bytes, signing_key=entry.signing_key)

    def close(self) -> None:
        """Tear down any still-active ephemeral Colab sessions and clear tracked job state."""

        with self._lock:
            active = list(self._active.values())
            self._active.clear()
            self._finished.clear()
        for entry in active:
            self._teardown_session(entry)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def finished_count(self) -> int:
        with self._lock:
            return len(self._finished)


_DEFAULT_DIRECT_COLAB_BACKEND = DirectColabJobBackend()


def submit_direct_colab_callable(
    *,
    config: ColabConfig,
    callable_name: str,
    artifact: CallableArtifact,
    workspace: WorkspaceArchive | None = None,
    workspace_signature: str | None = None,
    signing_key: bytes | None = None,
    runner: ColabCommandRunner | None = None,
    backend: DirectColabJobBackend | None = None,
) -> EyvanJob[tp.Any]:
    """Execute a serialized Eyvan callable directly on a Google Colab runtime via ``colab``."""

    if config.secret_mounts:
        raise ValueError(
            "direct ColabConfig execution does not support control-plane secret_mounts; "
            "pass fleet=... to submit through an Eyvan control plane"
        )

    runtime = ColabCliRuntime(
        colab_bin=config.colab_bin,
        auth=config.auth,
        state_dir=config.state_dir,
        runner=runner,
    )
    job_backend = backend if backend is not None else _DEFAULT_DIRECT_COLAB_BACKEND
    job_id = f"colab-{uuid.uuid4().hex[:16]}"
    ephemeral = config.reuse_session is None
    session = config.reuse_session if config.reuse_session is not None else f"eyvan-{uuid.uuid4().hex[:12]}"
    teardown = bool(config.teardown_on_exit)
    created_session = False

    try:
        if ephemeral:
            runtime.new_session(session, accelerator=config.type)
            created_session = True
        else:
            alive, _, _ = runtime.probe_session(session)
            if not alive:
                runtime.new_session(session, accelerator=config.type)
                created_session = True

        if config.gcp_auth:
            runtime.auth_gcp(session)

        python_exe = ensure_colab_python_env(
            runtime,
            session,
            target_python=artifact.python,
            dependencies=config.dependencies,
            match_python_version=config.match_python_version,
            require_cloudpickle=True,
        )

        job_dir = remote_job_dir(job_id)
        remote_runner = f"{job_dir}/runner.py"
        remote_result = f"{job_dir}/result.bin"
        extra_files: dict[str, bytes] = {
            "runner.py": callable_runner_source(),
            "callable.bin": artifact.payload,
        }
        argv: list[str] = [
            python_exe,
            remote_runner,
            "--job-dir",
            job_dir,
            "--callable-sha256",
            artifact.sha256,
            "--callable-python",
            artifact.python,
        ]
        if artifact.signature is not None:
            argv.extend(["--callable-signature", artifact.signature])
        if workspace is not None:
            extra_files["workspace.tar.gz"] = workspace.payload
            argv.extend(
                [
                    "--workspace-tar",
                    f"{job_dir}/workspace.tar.gz",
                    "--workspace-sha256",
                    workspace.sha256,
                ]
            )
            if workspace_signature is not None:
                argv.extend(["--workspace-signature", workspace_signature])

        env: dict[str, str] = {
            "EYVAN_JOB_ID": job_id,
            "EYVAN_COLAB_SESSION": session,
            "EYVAN_REPLICA_INDEX": "0",
            "EYVAN_REPLICA_COUNT": "1",
        }
        if signing_key is not None:
            env["EYVAN_CALLABLE_SIGNING_KEY"] = signing_key.decode("utf-8")

        setup_spec: dict[str, tp.Any] | None = None
        if (setup := config.setup_request) is not None:
            setup_spec = {
                "script": setup.script,
                "url": setup.url,
                "args": list(setup.args),
                "sha256": setup.sha256,
            }

        stage_and_launch_job(
            runtime,
            session,
            job_dir=job_dir,
            argv=argv,
            env=env,
            setup=setup_spec,
            extra_files=extra_files,
        )
    except BaseException:
        if created_session and teardown:
            try:
                runtime.stop_session(session, missing_ok=True)
            except Exception:
                logger.debug("cleanup stop failed for Colab session %r", session, exc_info=True)
        raise

    entry = _ColabJobEntry(
        job_id=job_id,
        callable_name=callable_name,
        session=session,
        remote_dir=job_dir,
        remote_result_path=remote_result,
        runtime=runtime,
        teardown_on_exit=teardown,
        poll_interval_s=config.poll_interval_s,
        signing_key=signing_key,
    )
    job_backend.register(entry)
    result_uri = f"{format_colab_endpoint(session)}{remote_result}"

    def _read_result(_uri: str) -> tp.Any:
        return job_backend.read_result(job_id)

    return EyvanJob(
        id=job_id,
        result_uri=result_uri,
        backend=job_backend,
        result_reader=_read_result,
    )


__all__ = (
    "DirectColabJobBackend",
    "submit_direct_colab_callable",
)
