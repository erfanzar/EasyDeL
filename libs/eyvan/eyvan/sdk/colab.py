# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct Google Colab CLI SDK execution backend (zero control-plane server required)."""

from __future__ import annotations

import atexit
import logging
import sys
import tempfile
import threading
import time
import typing as tp
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers.colab.cli import ColabCliRuntime, ColabCommandRunner, format_colab_endpoint
from eyvan.capacity.providers.colab.runner import (
    callable_runner_source,
    ensure_colab_python_env,
    poll_remote_job,
    read_remote_log_page,
    read_remote_logs,
    remote_job_dir,
    signal_remote_job,
    stage_and_launch_job,
)
from eyvan.records import CommandExecution, WorkloadDefinition, WorkloadRecord, WorkloadState
from eyvan.sdk.client.jobs import ColabConfig, EyvanJob, JobCompletion
from eyvan.worker.runtime.callable_protocol import CallableArtifact, load_result
from eyvan.worker.runtime.log_records import LogPage, LogRecord

if tp.TYPE_CHECKING:
    from eyvan._internal.workspace import WorkspaceArchive

logger = logging.getLogger(__name__)
R = tp.TypeVar("R")
LogSink: tp.TypeAlias = tp.Callable[[str], object] | tp.TextIO

_MAX_TRACKED_FINISHED_JOBS = 256
_MAX_RETRY_BACKOFF_S = 5.0
_RETRYABLE_PROVISION_CODES = frozenset(
    {
        CapacityProviderFailureCode.STOCKOUT,
        CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
        CapacityProviderFailureCode.PREEMPTED,
    }
)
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


def _emit_log_line(sink: LogSink, line: str) -> None:
    if callable(sink):
        sink(line)
        return
    sink.write(f"{line}\n")
    sink.flush()


@dataclass(frozen=True, slots=True)
class _LaunchSpec:
    config: ColabConfig
    artifact: CallableArtifact
    workspace: WorkspaceArchive | None
    workspace_signature: str | None
    signing_key: bytes | None


def _launch_colab_attempt(
    runtime: ColabCliRuntime,
    *,
    job_id: str,
    attempt: int,
    spec: _LaunchSpec,
    existing_session: str | None = None,
) -> tuple[str, str, str]:
    """Provision/reuse a Colab session, ensure Python env, upload artifacts, and start supervisor."""

    config = spec.config
    ephemeral = config.reuse_session is None
    if existing_session is not None:
        session = existing_session
    elif config.reuse_session is not None:
        session = config.reuse_session
    else:
        session = f"eyvan-{uuid.uuid4().hex[:12]}"
    teardown = bool(config.teardown_on_exit)
    created_session = False

    def _provision_with_retries() -> bool:
        max_attempts = max(1, config.max_retries + 1)
        for idx in range(1, max_attempts + 1):
            try:
                runtime.new_session(session, accelerator=config.type)
                return True
            except CapacityProviderError as exc:
                if exc.code not in _RETRYABLE_PROVISION_CODES or idx >= max_attempts:
                    raise
                delay = min(config.retry_backoff_s * idx, _MAX_RETRY_BACKOFF_S)
                if delay > 0:
                    time.sleep(delay)
        return False

    try:
        if existing_session is not None:
            alive, _, _ = runtime.probe_session(session)
            if not alive:
                created_session = _provision_with_retries()
        elif ephemeral:
            created_session = _provision_with_retries()
        else:
            alive, _, _ = runtime.probe_session(session)
            if not alive:
                created_session = _provision_with_retries()

        if config.gcp_auth and (created_session or attempt == 1):
            runtime.auth_gcp(session)

        python_exe = ensure_colab_python_env(
            runtime,
            session,
            target_python=spec.artifact.python,
            dependencies=config.dependencies,
            match_python_version=config.match_python_version,
            require_cloudpickle=True,
        )

        attempt_key = job_id if attempt == 1 else f"{job_id}-attempt-{attempt}"
        job_dir = remote_job_dir(attempt_key)
        remote_runner = f"{job_dir}/runner.py"
        remote_result = f"{job_dir}/result.bin"
        extra_files: dict[str, bytes] = {
            "runner.py": callable_runner_source(),
            "callable.bin": spec.artifact.payload,
        }
        argv: list[str] = [
            python_exe,
            remote_runner,
            "--job-dir",
            job_dir,
            "--callable-sha256",
            spec.artifact.sha256,
            "--callable-python",
            spec.artifact.python,
        ]
        if spec.artifact.signature is not None:
            argv.extend(["--callable-signature", spec.artifact.signature])
        if spec.workspace is not None:
            extra_files["workspace.tar.gz"] = spec.workspace.payload
            argv.extend(
                [
                    "--workspace-tar",
                    f"{job_dir}/workspace.tar.gz",
                    "--workspace-sha256",
                    spec.workspace.sha256,
                ]
            )
            if spec.workspace_signature is not None:
                argv.extend(["--workspace-signature", spec.workspace_signature])

        env: dict[str, str] = {
            "EYVAN_JOB_ID": job_id,
            "EYVAN_COLAB_SESSION": session,
            "EYVAN_ATTEMPT": str(attempt),
            "EYVAN_REPLICA_INDEX": "0",
            "EYVAN_REPLICA_COUNT": "1",
        }
        if spec.signing_key is not None:
            env["EYVAN_CALLABLE_SIGNING_KEY"] = spec.signing_key.decode("utf-8")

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
            python_bin=python_exe,
            extra_files=extra_files,
        )
    except BaseException:
        if created_session and teardown:
            try:
                runtime.stop_session(session, missing_ok=True)
            except Exception:
                logger.debug("cleanup stop failed for Colab session %r", session, exc_info=True)
        raise

    return session, job_dir, remote_result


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
    stream_logs: bool = False
    launch_spec: _LaunchSpec | None = None
    attempt: int = 1
    preemption_retries_used: int = 0
    failure_retries_used: int = 0
    state: WorkloadState = WorkloadState.RUNNING
    message: str | None = None
    prior_logs: list[str] = field(default_factory=list)
    cached_logs: str | None = None
    log_cursor: str = ""
    result_bytes: bytes | None = None
    cancelled: bool = False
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

    def _drain_stream_logs(
        self,
        entry: _ColabJobEntry,
        *,
        sink: LogSink | None,
        is_terminal: bool = False,
    ) -> None:
        if sink is None or entry.torn_down:
            return
        records, next_cursor, unavailable, _ = read_remote_log_page(
            entry.runtime,
            entry.session,
            job_dir=entry.remote_dir,
            after=entry.log_cursor,
            limit=500,
            is_terminal=is_terminal,
        )
        if unavailable:
            return
        for line, _cursor in records:
            _emit_log_line(sink, line)
        entry.log_cursor = next_cursor

    def _combine_logs(self, entry: _ColabJobEntry, current: str) -> str:
        parts = [chunk for chunk in entry.prior_logs if chunk]
        if current:
            parts.append(current)
        return "\n".join(parts)

    def _finalize(
        self,
        entry: _ColabJobEntry,
        *,
        state: WorkloadState,
        message: str | None,
        fetch_result: bool,
        log_sink: LogSink | None = None,
    ) -> None:
        if entry.torn_down:
            return
        self._drain_stream_logs(entry, sink=log_sink, is_terminal=True)
        if entry.cached_logs is None:
            try:
                current = read_remote_logs(entry.runtime, entry.session, job_dir=entry.remote_dir)
            except Exception:
                current = ""
            entry.cached_logs = self._combine_logs(entry, current)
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
        # Release serialized payload/workspace bytes once terminal so finished cache stays small.
        entry.launch_spec = None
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

    def _maybe_retry(
        self,
        entry: _ColabJobEntry,
        *,
        kind: tp.Literal["preemption", "failure"],
        reason: str,
        log_sink: LogSink | None = None,
    ) -> bool:
        if entry.cancelled or entry.launch_spec is None:
            return False
        cfg = entry.launch_spec.config
        if kind == "preemption":
            if entry.preemption_retries_used >= cfg.max_preemption_retries:
                return False
            entry.preemption_retries_used += 1
            retry_idx = entry.preemption_retries_used
            budget = cfg.max_preemption_retries
        else:
            if entry.failure_retries_used >= cfg.max_failure_retries:
                return False
            entry.failure_retries_used += 1
            retry_idx = entry.failure_retries_used
            budget = cfg.max_failure_retries

        self._drain_stream_logs(entry, sink=log_sink, is_terminal=True)
        try:
            prev_log = read_remote_logs(entry.runtime, entry.session, job_dir=entry.remote_dir)
        except Exception:
            prev_log = ""
        if prev_log:
            entry.prior_logs.append(prev_log)
        banner = f"[eyvan colab] {kind} retry {retry_idx}/{budget} after attempt {entry.attempt}: {reason}"
        entry.prior_logs.append(banner)
        if log_sink is not None:
            _emit_log_line(log_sink, banner)

        reuse_existing = cfg.reuse_session if kind == "failure" else None
        if entry.teardown_on_exit and kind == "preemption":
            _unregister_ephemeral_session(entry.job_id)
            try:
                entry.runtime.stop_session(entry.session, missing_ok=True)
            except Exception:
                logger.debug("cleanup stop before retry failed for %r", entry.session, exc_info=True)

        delay = min(cfg.retry_backoff_s * retry_idx, _MAX_RETRY_BACKOFF_S)
        if delay > 0:
            time.sleep(delay)

        next_attempt = entry.attempt + 1
        try:
            session, job_dir, result_path = _launch_colab_attempt(
                entry.runtime,
                job_id=entry.job_id,
                attempt=next_attempt,
                spec=entry.launch_spec,
                existing_session=reuse_existing,
            )
        except Exception as exc:
            self._finalize(
                entry,
                state=WorkloadState.FAILED,
                message=f"Colab {kind} retry {retry_idx}/{budget} failed to launch: {exc}",
                fetch_result=False,
                log_sink=log_sink,
            )
            return True

        old_session = entry.session
        entry.attempt = next_attempt
        entry.session = session
        entry.remote_dir = job_dir
        entry.remote_result_path = result_path
        entry.log_cursor = ""
        entry.state = WorkloadState.RUNNING
        entry.message = banner
        if entry.teardown_on_exit:
            if old_session != session:
                try:
                    entry.runtime.stop_session(old_session, missing_ok=True)
                except Exception:
                    pass
            _register_ephemeral_session(entry.job_id, entry.runtime, session)
        return True

    def _refresh(self, entry: _ColabJobEntry, *, log_sink: LogSink | None = None) -> _ColabJobEntry:
        if entry.state in {WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED}:
            return entry
        try:
            polled = poll_remote_job(entry.runtime, entry.session, job_dir=entry.remote_dir)
        except CapacityProviderError as exc:
            if exc.code in _RETRYABLE_PROVISION_CODES:
                detail = f"Colab session {entry.session!r} was preempted or disconnected: {exc.diagnostic}"
                if self._maybe_retry(entry, kind="preemption", reason=detail, log_sink=log_sink):
                    return entry
                self._finalize(
                    entry,
                    state=WorkloadState.FAILED,
                    message=detail,
                    fetch_result=False,
                    log_sink=log_sink,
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
            self._finalize(entry, state=WorkloadState.SUCCEEDED, message=msg_str, fetch_result=True, log_sink=log_sink)
        elif remote_status == "STOPPED":
            self._finalize(
                entry,
                state=WorkloadState.CANCELLED,
                message=msg_str or "Colab job stopped",
                fetch_result=False,
                log_sink=log_sink,
            )
        elif remote_status == "FAILED":
            err = polled.get("error")
            if isinstance(err, dict) and isinstance(err.get("type"), str):
                err_msg = str(err.get("message") or "")
                msg_str = f"{err['type']}: {err_msg}" if err_msg else str(err["type"])
            reason = msg_str or "Colab callable failed"
            if self._maybe_retry(entry, kind="failure", reason=reason, log_sink=log_sink):
                return entry
            self._finalize(
                entry,
                state=WorkloadState.FAILED,
                message=reason,
                fetch_result=False,
                log_sink=log_sink,
            )
        elif not alive and bool(polled.get("exists")):
            reason = "Colab job supervisor exited unexpectedly before recording completion"
            if self._maybe_retry(entry, kind="preemption", reason=reason, log_sink=log_sink):
                return entry
            self._finalize(
                entry,
                state=WorkloadState.FAILED,
                message=reason,
                fetch_result=False,
                log_sink=log_sink,
            )
        else:
            entry.state = WorkloadState.RUNNING if remote_status == "RUNNING" else WorkloadState.PENDING
            self._drain_stream_logs(entry, sink=log_sink, is_terminal=False)
        return entry

    def wait(
        self,
        job_id: str,
        timeout: float | None = None,
        *,
        stream_logs: bool | None = None,
        log_sink: LogSink | None = None,
    ) -> JobCompletion:
        entry = self._get(job_id)
        should_stream = entry.stream_logs if stream_logs is None else bool(stream_logs)
        sink: LogSink | None = (log_sink if log_sink is not None else sys.stderr) if should_stream else None
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            entry = self._refresh(entry, log_sink=sink)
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
            current = read_remote_logs(entry.runtime, entry.session, job_dir=entry.remote_dir)
        except CapacityProviderError:
            current = ""
        return self._combine_logs(entry, current)

    def log_page(self, job_id: str, *, after: str = "", limit: int = 200) -> LogPage:
        entry = self._get(job_id)
        is_terminal = entry.state in {WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED}
        if entry.torn_down:
            if after:
                return LogPage(records=(), next_cursor=after)
            lines = (entry.cached_logs or "").splitlines()
            records = tuple(LogRecord(line, "stdout", None, f"b{idx + 1}", 0) for idx, line in enumerate(lines[:limit]))
            return LogPage(records=records, next_cursor=records[-1].cursor if records else "")
        raw_records, next_cursor, unavailable, detail = read_remote_log_page(
            entry.runtime,
            entry.session,
            job_dir=entry.remote_dir,
            after=after,
            limit=limit,
            is_terminal=is_terminal,
        )
        if unavailable:
            return LogPage(unavailable=True, detail=detail)
        return LogPage(
            records=tuple(LogRecord(msg, "stdout", None, cursor, 0) for msg, cursor in raw_records),
            next_cursor=next_cursor,
        )

    def cancel(self, job_id: str) -> WorkloadRecord:
        entry = self._get(job_id)
        entry.cancelled = True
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
    log_sink: LogSink | None = None,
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
    spec = _LaunchSpec(
        config=config,
        artifact=artifact,
        workspace=workspace,
        workspace_signature=workspace_signature,
        signing_key=signing_key,
    )
    session, job_dir, remote_result = _launch_colab_attempt(runtime, job_id=job_id, attempt=1, spec=spec)
    entry = _ColabJobEntry(
        job_id=job_id,
        callable_name=callable_name,
        session=session,
        remote_dir=job_dir,
        remote_result_path=remote_result,
        runtime=runtime,
        teardown_on_exit=bool(config.teardown_on_exit),
        poll_interval_s=config.poll_interval_s,
        signing_key=signing_key,
        stream_logs=config.stream_logs,
        launch_spec=spec,
    )
    job_backend.register(entry)
    result_uri = f"{format_colab_endpoint(session)}{remote_result}"

    def _read_result(_uri: str) -> tp.Any:
        return job_backend.read_result(job_id)

    def _wait_progress(jid: str, timeout: float | None) -> JobCompletion:
        return job_backend.wait(jid, timeout, stream_logs=config.stream_logs, log_sink=log_sink)

    return EyvanJob(
        id=job_id,
        result_uri=result_uri,
        backend=job_backend,
        result_reader=_read_result,
        progress_waiter=_wait_progress,
    )


__all__ = (
    "DirectColabJobBackend",
    "LogSink",
    "submit_direct_colab_callable",
)
