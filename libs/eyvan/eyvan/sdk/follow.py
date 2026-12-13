# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Attach to a running workload: its output on stdout, its progress on stderr."""

from __future__ import annotations

import time
import typing as tp
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from eyvan._internal.json_types import JsonValue, is_json_object
from eyvan.records import WorkloadRecord, WorkloadState
from eyvan.sdk.client.sync import UNREACHABLE_GRACE_S
from eyvan.sdk.client.transport import EyvanUnavailableError
from eyvan.sdk.commands.http import EyvanApiError
from eyvan.sdk.job_receipt import JobLifecycleState, JobLifecycleUpdate, JobTerminalOutput
from eyvan.sdk.lifecycle import TERMINAL_STATES, workload_lifecycle_update
from eyvan.sdk.log_format import fold_log_line
from eyvan.sdk.setup_progress import SetupLine, SetupStreamTracker
from eyvan.worker.runtime.log_records import routine_unit_chatter

EXIT_SUCCEEDED = 0
EXIT_FAILED = 1
EXIT_CANCELLED = 2
EXIT_DETACHED = 130
_EXIT_STATUS = {
    WorkloadState.SUCCEEDED: EXIT_SUCCEEDED,
    WorkloadState.FAILED: EXIT_FAILED,
    WorkloadState.CANCELLED: EXIT_CANCELLED,
}
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86_400}
_T = tp.TypeVar("_T")


@dataclass(frozen=True, slots=True)
class FollowOutcome:
    """How a followed workload ended, and what the process should exit with."""

    state: WorkloadState | None
    exit_code: int
    detached: bool = False


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class _LogWindow:
    """One page of output as the follower needs it."""

    lines: tuple[tuple[int, str, datetime | None], ...] = ()
    provenance: tuple[tuple[int | None, str | None], ...] = ()
    cursor: str = ""
    attempt_changed: bool = False
    expected_ranks: int | None = None
    detail: str = ""
    unavailable: bool = False
    raw_record_count: int = 0
    truncated_ranks: tuple[int, ...] = ()

    @classmethod
    def parse(cls, payload: JsonValue) -> _LogWindow:
        if not is_json_object(payload):
            return cls()
        raw = payload.get("records")
        lines: list[tuple[int, str, datetime | None]] = []
        provenance: list[tuple[int | None, str | None]] = []
        for record in raw if isinstance(raw, list) else ():
            if not is_json_object(record):
                continue
            message = record.get("message")
            if not isinstance(message, str) or routine_unit_chatter(message):
                continue
            host = record.get("host")
            provenance.append((_int_or_none(record.get("pid")), host if isinstance(host, str) else None))
            rank = _int_or_none(record.get("rank"))
            lines.append((rank if rank is not None and rank >= 0 else 0, message, _timestamp(record.get("timestamp"))))
        cursor = payload.get("next_cursor")
        detail = payload.get("detail")
        truncated = payload.get("truncated_ranks")
        ranks = (
            tuple(sorted({r for r in truncated if (v := _int_or_none(r)) is not None and v >= 0}))
            if isinstance(truncated, list)
            else ()
        )
        return cls(
            lines=tuple(lines),
            provenance=tuple(provenance),
            cursor=cursor if isinstance(cursor, str) else "",
            attempt_changed=bool(payload.get("attempt_changed")),
            expected_ranks=_int_or_none(payload.get("expected_ranks")),
            detail=detail if isinstance(detail, str) else "",
            unavailable=bool(payload.get("unavailable")),
            raw_record_count=len(raw) if isinstance(raw, list) else 0,
            truncated_ranks=ranks,
        )


def parse_duration(value: str) -> timedelta:
    """Parse ``30s``, ``10m``, ``2h`` or ``1d`` into a duration."""

    text = value.strip().lower()
    if len(text) < 2 or text[-1] not in _DURATION_UNITS or not text[:-1].isdigit():
        raise ValueError(f"{value!r} is not a duration; write one of {', '.join(f'10{u}' for u in _DURATION_UNITS)}")
    return timedelta(seconds=int(text[:-1]) * _DURATION_UNITS[text[-1]])


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class _Transport(tp.Protocol):
    def request(
        self, method: str, path: str, *, params: tp.Any = None, json: tp.Any = None, headers: tp.Any = None
    ) -> JsonValue: ...


def _ray_style_prefix(rank: int, provenance: tuple[int | None, str | None]) -> str:
    pid, host = provenance
    parts = [*(f"pid={pid}" for _ in (0,) if pid is not None), *(host for _ in (0,) if host is not None)]
    return f"(Worker {', '.join(parts)}) " if parts else f"(rank {rank}) "


@dataclass(slots=True)
class WorkloadFollower:
    """Print a workload's output as it appears and end when the workload does."""

    client: _Transport
    output: JobTerminalOutput = field(default_factory=JobTerminalOutput)
    write: tp.Callable[[str], None] = print
    poll_interval: float = 2.0
    page_limit: int = 200
    sleep: tp.Callable[[float], None] = time.sleep
    max_pages_per_poll: int = 64
    since: timedelta | None = None
    collapse_setup: bool = False
    _cursor: str = ""
    _last_update: JobLifecycleUpdate | None = None
    _rank_prefixes: bool = False
    _reported_notes: set[str] = field(default_factory=set)
    _use_plain_logs: bool = False
    _plain_log_lines: int = 0
    _setup_tracker: SetupStreamTracker = field(default_factory=SetupStreamTracker)
    _deferred_running_update: JobLifecycleUpdate | None = None
    _user_output_started: bool = False

    def follow(self, workload_id: str) -> FollowOutcome:
        try:
            return self._follow(workload_id)
        except KeyboardInterrupt:
            self.output.detached(workload_id)
            return FollowOutcome(state=None, exit_code=EXIT_DETACHED, detached=True)
        finally:
            self._settle_output()

    def _reset_setup_state(self) -> None:
        if self.collapse_setup:
            self._setup_tracker.reset()
            self._deferred_running_update = None
            self._user_output_started = False

    def _follow(self, workload_id: str) -> FollowOutcome:
        while True:
            workload = self._workload(workload_id)
            if self.collapse_setup and workload is not None:
                self._setup_tracker.configure_from_setup(workload.spec.setup)
                if (
                    workload.state is WorkloadState.RUNNING
                    and workload.spec.setup is not None
                    and not self._user_output_started
                    and (self._last_update is None or self._last_update.state is not JobLifecycleState.RUNNING)
                ):
                    self._deferred_running_update = workload_lifecycle_update(workload)
            terminal = workload is not None and workload.state in TERMINAL_STATES
            failed = workload is not None and workload.state is WorkloadState.FAILED
            self._drain(workload_id, bounded=not terminal, terminal=terminal, failed=failed)
            if workload is not None:
                self._emit(workload)
            if terminal:
                assert workload is not None
                return FollowOutcome(state=workload.state, exit_code=_EXIT_STATUS[workload.state])
            self.sleep(self.poll_interval)

    def _workload(self, workload_id: str) -> WorkloadRecord | None:
        payload = self._request(f"/api/v1/workloads/{workload_id}")
        if not is_json_object(payload):
            return None
        try:
            return WorkloadRecord.model_validate(payload)
        except Exception:
            return None

    def _process_setup_line(
        self,
        rank: int,
        cleaned: str,
        provenance: tuple[int | None, str | None],
        *,
        workload_id: str,
        with_rank_prefix: bool,
    ) -> None:
        emitted, omission_note = self._setup_tracker.process(rank, cleaned, provenance, workload_id=workload_id)
        if omission_note is not None:
            self._settle_output()
            self.output.note(omission_note)
        if emitted:
            if not self._setup_tracker.failed:
                self._flush_deferred_running()
                self._user_output_started = True
            if with_rank_prefix:
                self._write_setup_lines(emitted)
            else:
                for _r, emitted_line, _prov in emitted:
                    self._settle_output()
                    self.write(emitted_line)
        elif self._setup_tracker.in_setup and not self._user_output_started:
            self._emit_update(JobLifecycleUpdate(JobLifecycleState.SETTING_UP, None, self._setup_tracker.summary))
        elif not self._setup_tracker.in_setup and not self._setup_tracker.failed:
            self._flush_deferred_running()

    def _drain(self, workload_id: str, *, bounded: bool = False, terminal: bool = True, failed: bool = False) -> bool:
        if self._use_plain_logs:
            return self._drain_plain_logs(workload_id, terminal=terminal, failed=failed)
        pages = 0
        seen_cursors = set()
        exhausted = False
        while not bounded or pages < self.max_pages_per_poll:
            if self._cursor in seen_cursors:
                self._note("log reading stopped because its cursor did not advance; output may be incomplete")
                break
            seen_cursors.add(self._cursor)
            pages += 1
            try:
                page_payload = self._request(
                    f"/api/v1/workloads/{workload_id}/log-page", params={"after": self._cursor, "limit": self.page_limit}
                )
            except EyvanApiError as error:
                if error.status_code == 501:
                    self._use_plain_logs = True
                    return self._drain_plain_logs(workload_id, terminal=terminal, failed=failed)
                raise
            window = _LogWindow.parse(page_payload)
            if (
                window.unavailable
                and not window.raw_record_count
                and "does not expose structured logs" in window.detail.lower()
            ):
                self._use_plain_logs = True
                return self._drain_plain_logs(workload_id, terminal=terminal, failed=failed)
            if window.attempt_changed:
                self.output.note("the job restarted; following the new attempt from its first line")
                self._cursor = ""
                self._reset_setup_state()
            if window.unavailable:
                self._note("job logs are unavailable; output may be incomplete")
            if window.truncated_ranks:
                ranks = ", ".join(str(r) for r in window.truncated_ranks[:20])
                suffix = f" (and {len(window.truncated_ranks) - 20} more)" if len(window.truncated_ranks) > 20 else ""
                self._note(f"job logs are incomplete for ranks: {ranks}{suffix}")
            if (window.expected_ranks is not None and window.expected_ranks > 1) or (
                not self._rank_prefixes and any(rank for rank, _msg, _at in window.lines)
            ):
                self._rank_prefixes = True
            cutoff = None if self.since is None else datetime.now(UTC) - self.since
            for index, (rank, message, at) in enumerate(window.lines):
                if cutoff is not None and at is not None and at < cutoff:
                    continue
                cleaned = fold_log_line(message)
                if self.collapse_setup:
                    self._process_setup_line(
                        rank, cleaned, window.provenance[index], workload_id=workload_id, with_rank_prefix=True
                    )
                else:
                    self._write_line(rank, cleaned, window.provenance[index])
            if window.cursor:
                self._cursor = window.cursor
            if not window.raw_record_count:
                exhausted = not window.unavailable
                break
        if terminal and self.collapse_setup:
            self._finish_setup_drain(workload_id, failed=failed)
        return exhausted

    def _write_line(self, rank: int, message: str, provenance: tuple[int | None, str | None]) -> None:
        self._settle_output()
        if self._rank_prefixes:
            from eyvan.sdk.terminal import cyan

            self.write(f"{cyan(_ray_style_prefix(rank, provenance))}{message}")
        else:
            self.write(message)

    def _write_setup_lines(self, lines: tp.Sequence[SetupLine]) -> None:
        for rank, line, provenance in lines:
            self._write_line(rank, line, provenance)

    def _finish_setup_drain(self, workload_id: str, *, failed: bool) -> None:
        self._setup_tracker.finish_drain(
            workload_id,
            failed=failed,
            emit_lines=self._write_setup_lines,
            emit_note=lambda note: (self._settle_output(), self.output.note(note)) and None,
        )

    def _drain_plain_logs(self, workload_id: str, *, terminal: bool, failed: bool = False) -> bool:
        text = self._request_text(f"/api/v1/workloads/{workload_id}/logs")
        if not text or text.startswith("[eyvan] this workload has not been dispatched to a cell yet"):
            if not text and terminal and self.collapse_setup:
                self._finish_setup_drain(workload_id, failed=failed)
            return True
        lines = text[:-1].split("\n") if text.endswith("\n") else text.split("\n")
        if not terminal and not text.endswith("\n") and lines:
            lines = lines[:-1]
        if len(lines) < self._plain_log_lines:
            self._plain_log_lines = 0
            self._reset_setup_state()
        for line in lines[self._plain_log_lines :]:
            cleaned = fold_log_line(line)
            if routine_unit_chatter(cleaned):
                continue
            if self.collapse_setup:
                self._process_setup_line(0, cleaned, (None, None), workload_id=workload_id, with_rank_prefix=False)
            else:
                self._settle_output()
                self.write(cleaned)
        self._plain_log_lines = len(lines)
        if terminal and self.collapse_setup:
            self._finish_setup_drain(workload_id, failed=failed)
        return True

    def _retry_unavailable(self, call: tp.Callable[[], _T]) -> _T:
        unreachable_since: float | None = None
        while True:
            try:
                return call()
            except EyvanUnavailableError:
                now = time.monotonic()
                unreachable_since = now if unreachable_since is None else unreachable_since
                remaining = UNREACHABLE_GRACE_S - (now - unreachable_since)
                if remaining <= 0:
                    raise
                self.sleep(min(self.poll_interval, remaining))

    def _request_text(self, path: str) -> str | None:
        request_text = getattr(self.client, "request_text", None)
        value = (
            self._retry_unavailable(lambda: request_text("GET", path)) if callable(request_text) else self._request(path)
        )
        return value if isinstance(value, str) else None

    def _request(self, path: str, *, params: tp.Mapping[str, tp.Any] | None = None) -> JsonValue:
        return self._retry_unavailable(lambda: self.client.request("GET", path, params=params))

    def _note(self, message: str) -> None:
        if message not in self._reported_notes:
            self._settle_output()
            self.output.note(message)
            self._reported_notes.add(message)

    def _settle_output(self) -> None:
        if callable(settle := getattr(self.output, "settle", None)):
            settle()

    def _flush_deferred_running(self) -> None:
        pending, self._deferred_running_update = self._deferred_running_update, None
        if pending is not None:
            self._emit_update(pending)

    def _emit_update(self, update: JobLifecycleUpdate) -> None:
        if update.state is JobLifecycleState.RUNNING:
            self._deferred_running_update = None
        if update == self._last_update:
            return
        if self._last_update is not None and update.diagnostic == self._last_update.diagnostic:
            update = replace(update, diagnostic=None)
        if update == self._last_update:
            return
        self.output.lifecycle(update)
        self._last_update = update

    def _emit(self, workload: WorkloadRecord) -> None:
        update = workload_lifecycle_update(workload)
        if self.collapse_setup:
            if self._setup_tracker.in_setup and update.state in {
                JobLifecycleState.DISPATCHING,
                JobLifecycleState.RUNNING,
            }:
                if update.state is JobLifecycleState.RUNNING:
                    self._deferred_running_update = update
                if not self._user_output_started:
                    self._emit_update(
                        JobLifecycleUpdate(JobLifecycleState.SETTING_UP, None, self._setup_tracker.summary)
                    )
                return
            if update.state is JobLifecycleState.RUNNING and self._user_output_started:
                self._last_update = update
                return
        self._emit_update(update)


__all__ = ("EXIT_CANCELLED", "EXIT_DETACHED", "EXIT_FAILED", "EXIT_SUCCEEDED", "FollowOutcome", "WorkloadFollower")
