# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SDK adapter that submits decorated callables through Eyvan's HTTP API."""

from __future__ import annotations

import typing as tp
from collections import deque
from dataclasses import replace

from pydantic import ValidationError
from rich.text import Text

from eyvan.artifacts import ArtifactStore
from eyvan.capacity.acquisition_backoff import is_acquisition_backoff_reason
from eyvan.capacity.autoscale import AutoscaleConfigCache, QueueAdmissionDenialRecorder
from eyvan.records import (
    CallableExecution,
    CapacityClass,
    PlacementMode,
    WorkloadProgress,
    WorkloadProgressPhase,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.sdk.client.jobs import (
    DEFAULT_RECLAIM_GRACE_SECONDS,
    AcceleratorConfig,
    CallableSubmission,
    EyvanJob,
    EyvanPlacementError,
    JobCompletion,
    format_reclaim_status,
    placement_error_labels,
    reject_remote_callable_signature,
    reject_remote_callable_signing_key,
)
from eyvan.sdk.client.sync import EyvanClient
from eyvan.sdk.client.transport import EyvanHTTPError, EyvanUnavailableError
from eyvan.sdk.follow import EXIT_DETACHED, _LogWindow
from eyvan.sdk.job_receipt import JobLifecycleState, JobLifecycleUpdate, JobSubmissionReceipt, JobTerminalOutput
from eyvan.sdk.lifecycle import (
    TERMINAL_STATES,
    running_workload_update,
    terminal_workload_update,
    worker_count,
    worker_request,
)
from eyvan.sdk.log_format import fold_log_line, parse_tqdm_progress
from eyvan.sdk.setup_progress import SetupLine, SetupStreamTracker
from eyvan.server.api.schemas import CapacityClassUnavailableErrorResponse, NoMatchingCapacityPoolErrorResponse
from eyvan.worker.runtime.results import load_result

R = tp.TypeVar("R")
_ATOMIC_ALLOCATION = "atomic allocation"
_UNSET_TERMINAL_RESULT_URI = object()
_MAX_CACHED_TERMINAL_RESULT_URIS = 256

_REQUEUE_WAITING_STATES = frozenset(
    {
        JobLifecycleState.REQUESTING,
        JobLifecycleState.QUEUED,
        JobLifecycleState.PROVISIONING,
        JobLifecycleState.ALLOCATED,
        JobLifecycleState.CONNECTING,
        JobLifecycleState.READY,
        JobLifecycleState.DISPATCHING,
    }
)
_RECLAIM_SUMMARY_STATES = frozenset(
    {JobLifecycleState.REQUESTING, JobLifecycleState.QUEUED, JobLifecycleState.READY, JobLifecycleState.CHECKPOINTING}
)
_TERMINAL_LIFECYCLE_STATES = frozenset(
    {JobLifecycleState.SUCCEEDED, JobLifecycleState.FAILED, JobLifecycleState.CANCELLED}
)


def _job_words(line: str) -> Text:
    return Text.from_ansi(line) if "\x1b" in line else Text(line)


def _chorus_groups(lines: tp.Sequence[tuple[int, str]]) -> list[tuple[int, ...]]:
    """Group ``(rank, message)`` lines into display-ordered chorus groups."""

    occurrences: dict[tuple[int, str], int] = {}
    group_ids: dict[tuple[str, int], int] = {}
    members: list[dict[int, int]] = []
    first_seen: list[int] = []
    queues: dict[int, deque[int]] = {}
    for index, (rank, message) in enumerate(lines):
        nth = occurrences.get((rank, message), 0)
        occurrences[(rank, message)] = nth + 1
        group = group_ids.setdefault((message, nth), len(members))
        if group == len(members):
            members.append({})
            first_seen.append(index)
        members[group][rank] = index
        queues.setdefault(rank, deque()).append(group)

    ordered: list[tuple[int, ...]] = []
    while queues:
        holders: dict[int, list[int]] = {}
        for rank, queue in queues.items():
            holders.setdefault(queue[0], []).append(rank)
        ready = [group for group, ranks in holders.items() if len(ranks) == len(members[group])]
        chosen = min(ready or holders, key=first_seen.__getitem__)
        ranks = holders[chosen]
        ordered.append(tuple(sorted(members[chosen].pop(rank) for rank in ranks)))
        for rank in ranks:
            queues[rank].popleft()
            if not queues[rank]:
                del queues[rank]
    return ordered


def _attributed(prefix: str, line: str) -> Text:
    attributed = Text()
    attributed.append(prefix, style="cyan")
    attributed.append_text(_job_words(line))
    return attributed


def _allocation(placement: PlacementMode, cells: int, *, suffix: str = "") -> str:
    if placement is PlacementMode.ATOMIC:
        return f"one {_ATOMIC_ALLOCATION}{suffix}"
    noun = f"elastic cell{suffix}" if cells == 1 else f"elastic cell{suffix}s"
    return f"one {noun}" if cells == 1 else f"{cells} {noun}"


def _tpu_vm_count(count: int) -> str:
    return f"{count} TPU VM" if count == 1 else f"{count} TPU VMs"


def _existing_hardware_class(error: EyvanHTTPError, request: CallableSubmission) -> CapacityClass | None:
    try:
        ctx = CapacityClassUnavailableErrorResponse.model_validate_json(error.response.content).context
    except ValidationError:
        return None
    if (
        ctx.fleet != request.fleet
        or ctx.requested_accelerator_type != request.tpu.type
        or len(ctx.existing_hardware_capacity_classes) != 1
    ):
        return None
    try:
        return CapacityClass(ctx.existing_hardware_capacity_classes[0])
    except ValueError:
        return None


def _placement_error(error: EyvanHTTPError, *, config: AcceleratorConfig | None = None) -> EyvanPlacementError | None:
    try:
        ctx = NoMatchingCapacityPoolErrorResponse.model_validate_json(error.response.content).context
    except ValidationError:
        return None
    label, config_name = placement_error_labels(config)
    return EyvanPlacementError(
        fleet=ctx.fleet,
        requested_accelerator_type=ctx.requested_accelerator_type,
        available_accelerator_types=ctx.available_enabled_accelerator_types,
        fleets_providing_requested_type=ctx.fleets_providing_requested_type,
        available_fleets=ctx.available_fleets,
        accelerator_label=label,
        config_name=config_name,
    )


class _CallableProgressRenderer:
    """Render change-only autoscaling progress for one blocking callable result wait."""

    def __init__(
        self,
        client: EyvanClient,
        output: JobTerminalOutput,
        queue_admission_recorder: QueueAdmissionDenialRecorder | None,
    ) -> None:
        self._client = client
        self._output = output
        self._queue_admission_recorder = queue_admission_recorder
        self._last_update: JobLifecycleUpdate | None = None
        self._last_diagnostic: str | None = None
        self._log_cursor = ""
        self._setup_tracker = SetupStreamTracker()
        self._current_scope: str | None = None
        self._deferred_running_update: JobLifecycleUpdate | None = None
        self._user_output_started = False
        self._seen_attempt: int | None = None
        self._pending_log_attempt_reset = False
        self._saw_running = False
        self._announced_requeue_for_attempt: int | None = None
        self._output_since_last_lifecycle = False

    def _record_admission(self, workload: WorkloadRecord) -> None:
        if self._queue_admission_recorder is not None:
            self._queue_admission_recorder.record_workload(workload)

    def _note_capacity_loss(self, workload: WorkloadRecord, attempt: int | None, detail: str) -> None:
        if self._announced_requeue_for_attempt == attempt:
            return
        prefix = "Spot capacity" if workload.spec.capacity_class is CapacityClass.SPOT else "worker capacity"
        self._output.settle()
        self._output.note(f"{prefix} {detail}")
        self._announced_requeue_for_attempt = attempt

    def __call__(self, workload: WorkloadRecord) -> None:
        """Render one control-plane observation without repeating unchanged state."""

        self._setup_tracker.configure_from_setup(workload.spec.setup)
        terminal = workload.state in TERMINAL_STATES
        if not terminal and self._seen_attempt is not None and workload.attempt > self._seen_attempt:
            self._note_capacity_loss(
                workload,
                self._seen_attempt,
                f"lost on attempt {self._seen_attempt}; re-queuing as attempt {workload.attempt}",
            )
            self._setup_tracker.reset()
            self._deferred_running_update = self._last_update = None
            self._user_output_started = self._saw_running = False
            self._output_since_last_lifecycle = True
            self._pending_log_attempt_reset = bool(self._log_cursor)
        self._seen_attempt = workload.attempt
        if workload.state is WorkloadState.RUNNING:
            self._saw_running = True
        if terminal:
            self._drain_output(workload.id, terminal=True, failed=workload.state is WorkloadState.FAILED)
            self._record_admission(workload)
            self._emit(terminal_workload_update(workload))
            return
        reclaim_status = format_reclaim_status(workload)
        try:
            progress = self._client.get_workload_progress(workload.id)
        except EyvanHTTPError as error:
            if error.status_code not in {403, 404}:
                raise
            self._record_admission(workload)
            self._emit(self._with_reclaim_status(self._fallback_or_terminal_update(workload), reclaim_status))
            return
        except EyvanUnavailableError:
            self._record_admission(workload)
            self._emit_and_drain(
                workload, self._with_reclaim_status(self._fallback_or_terminal_update(workload), reclaim_status)
            )
            return
        self._record_admission(workload)
        update = self._with_reclaim_status(
            self._progress_update(progress, placement=workload.spec.placement), reclaim_status
        )
        self._emit_and_drain(workload, update)

    def _emit_and_drain(self, workload: WorkloadRecord, update: JobLifecycleUpdate) -> None:
        if update.scope is not None:
            self._current_scope = update.scope
        if (
            self._saw_running
            and update.state in _REQUEUE_WAITING_STATES
            and (self._last_update is None or self._last_update.state is not JobLifecycleState.PREEMPTED)
        ):
            self._note_capacity_loss(
                workload, self._seen_attempt, "lost while running; waiting for replacement capacity"
            )
            self._saw_running = False
            self._output_since_last_lifecycle = True
        if self._setup_tracker.in_setup and update.state in {JobLifecycleState.DISPATCHING, JobLifecycleState.RUNNING}:
            if update.state is JobLifecycleState.RUNNING:
                self._deferred_running_update = update
            if not self._user_output_started:
                self._emit_setup_status()
            self._drain_output(workload.id)
            return
        if (
            update.state is JobLifecycleState.RUNNING
            and workload.spec.setup is not None
            and not self._user_output_started
            and (self._last_update is None or self._last_update.state is not JobLifecycleState.RUNNING)
        ):
            self._deferred_running_update = update
            self._drain_output(workload.id)
            if not self._setup_tracker.in_setup and not self._setup_tracker.failed:
                self._flush_deferred_running()
            return
        self._emit(update)
        self._drain_output(workload.id)

    def _emit_setup_status(self) -> None:
        self._emit(JobLifecycleUpdate(JobLifecycleState.SETTING_UP, self._current_scope, self._setup_tracker.summary))

    def _flush_deferred_running(self) -> None:
        pending, self._deferred_running_update = self._deferred_running_update, None
        if pending is not None:
            self._emit(pending)

    @staticmethod
    def _with_reclaim_status(update: JobLifecycleUpdate, reclaim_status: str | None) -> JobLifecycleUpdate:
        if reclaim_status is None:
            return update
        field_name = "summary" if update.state in _RECLAIM_SUMMARY_STATES else "diagnostic"
        return replace(update, **{field_name: reclaim_status})

    def _emit(self, update: JobLifecycleUpdate) -> None:
        if update.state is JobLifecycleState.PREEMPTED:
            self._saw_running = False
            self._announced_requeue_for_attempt = self._seen_attempt
        if update == self._last_update:
            return
        if update.diagnostic == self._last_diagnostic:
            update = replace(update, diagnostic=None)
        if update == self._last_update:
            return
        previous = self._last_update
        if (
            previous is not None
            and not self._output_since_last_lifecycle
            and update.state == previous.state
            and update.state not in _TERMINAL_LIFECYCLE_STATES
        ):
            self._output.lifecycle_detail(update)
        else:
            self._output.lifecycle(update)
        self._last_update = update
        self._output_since_last_lifecycle = False
        if update.diagnostic is not None:
            self._last_diagnostic = update.diagnostic

    def _drain_output(self, workload_id: str, *, terminal: bool = False, failed: bool = False) -> None:
        pages = 0
        seen_cursors = set()
        attempt_restarted = False
        while terminal or pages < 16:
            if self._log_cursor in seen_cursors:
                break
            seen_cursors.add(self._log_cursor)
            pages += 1
            try:
                payload = self._client.workload_log_page(workload_id, after=self._log_cursor, limit=200)
            except (EyvanUnavailableError, EyvanHTTPError):
                break
            window = _LogWindow.parse(payload)
            if window.attempt_changed:
                if attempt_restarted:
                    break
                attempt_restarted = True
                seen_cursors.clear()
                self._log_cursor = ""
                self._setup_tracker.reset()
                if self._pending_log_attempt_reset:
                    self._pending_log_attempt_reset = False
                else:
                    self._deferred_running_update = None
                self._user_output_started = False
                continue
            self._emit_page(window, workload_id=workload_id)
            if not window.cursor or window.cursor == self._log_cursor:
                self._log_cursor = window.cursor or self._log_cursor
                break
            self._log_cursor = window.cursor
            self._pending_log_attempt_reset = False
        if terminal:
            self._setup_tracker.finish_drain(
                workload_id,
                failed=failed,
                emit_lines=self._emit_lines,
                emit_note=lambda note: (self._output.settle(), self._output.note(note)) and None,
            )

    def _emit_page(self, window: _LogWindow, *, workload_id: str | None = None) -> None:
        visible: list[SetupLine] = []
        omission_notes: list[str] = []
        for (rank, message, _at), provenance in zip(window.lines, window.provenance, strict=True):
            emitted, omission_note = self._setup_tracker.process(
                rank, fold_log_line(message), provenance, workload_id=workload_id
            )
            if omission_note is not None:
                omission_notes.append(omission_note)
            visible.extend(emitted)
        if omission_notes:
            self._output.settle()
            for note in omission_notes:
                self._output.note(note)
            self._output_since_last_lifecycle = True
        if visible:
            if not self._setup_tracker.failed:
                self._flush_deferred_running()
                self._user_output_started = True
            self._emit_lines(visible)
        if self._setup_tracker.in_setup and not self._user_output_started:
            self._emit_setup_status()
        elif not self._setup_tracker.in_setup and not self._setup_tracker.failed:
            self._flush_deferred_running()

    def _emit_lines(self, lines: tp.Sequence[SetupLine]) -> None:
        for group in _chorus_groups(tuple((rank, line) for rank, line, _ in lines)):
            _rank, line, provenance = lines[group[0]]
            tqdm = parse_tqdm_progress(line)
            if len(group) > 1:
                prefix = f"({len(group)}x Worker) "
                renderable: str | Text = _attributed(prefix, line)
            elif provenance[0] is None:
                prefix = ""
                renderable = _job_words(line)
            else:
                prefix = (
                    f"(Worker pid={provenance[0]}, {provenance[1]}) "
                    if provenance[1]
                    else f"(Worker pid={provenance[0]}) "
                )
                renderable = _attributed(prefix, line)
            self._output.output_line(
                renderable,
                progress_key=f"{prefix}{tqdm.label}" if tqdm is not None else None,
                progress_complete=tqdm is not None and tqdm.percent >= 100,
            )
            self._output_since_last_lifecycle = True

    @staticmethod
    def _required_workers(progress: WorkloadProgress) -> int:
        return progress.request.cells * progress.request.workers_per_cell

    @staticmethod
    def _scope(progress: WorkloadProgress) -> str:
        required = _CallableProgressRenderer._required_workers(progress)
        pool = progress.pool
        if pool is None:
            return worker_request(None, required)
        accel = pool.accelerator_type if pool.accelerator_type is not None else pool.node_type
        location = pool.zone if pool.zone is not None else pool.region
        return f"{worker_request(accel, required)} | {location}"

    @staticmethod
    def _diagnostic(progress: WorkloadProgress) -> str | None:
        if progress.retry is not None and progress.retry.diagnostic:
            return progress.retry.diagnostic
        return progress.failure_reason or progress.scheduling_reason

    def _progress_update(
        self, progress: WorkloadProgress, *, placement: PlacementMode = PlacementMode.ATOMIC
    ) -> JobLifecycleUpdate:
        phase = progress.phase
        allocation = _allocation(placement, progress.request.cells)
        required = self._required_workers(progress)
        ready = f"{progress.capacity.ready_workers}/{required} workers ready"
        diagnostic = self._diagnostic(progress)
        scope = self._scope(progress)
        simple: dict[WorkloadProgressPhase, tuple[JobLifecycleState, str, str | None]] = {
            WorkloadProgressPhase.WAITING_FOR_AUTOSCALER: (
                JobLifecycleState.REQUESTING,
                f"{ready} | requesting {allocation}",
                None,
            ),
            WorkloadProgressPhase.REQUESTING_CAPACITY: (
                JobLifecycleState.REQUESTING,
                f"{ready} | sending {_allocation(placement, progress.request.cells, suffix=' request')} to GCP",
                None,
            ),
            WorkloadProgressPhase.CAPACITY_ALLOCATED: (
                JobLifecycleState.ALLOCATED,
                f"{ready} | GCP allocated capacity; TPU workers are starting",
                None,
            ),
            WorkloadProgressPhase.WAITING_FOR_SCHEDULER: (
                JobLifecycleState.READY,
                f"{ready} | waiting for placement",
                None,
            ),
            WorkloadProgressPhase.WAITING_FOR_DISPATCH: (
                JobLifecycleState.DISPATCHING,
                "capacity leased | waiting for dispatch",
                None,
            ),
            WorkloadProgressPhase.READY_FOR_DISPATCH: (
                JobLifecycleState.DISPATCHING,
                f"{ready} | dispatching workload",
                None,
            ),
            WorkloadProgressPhase.DISPATCHING: (JobLifecycleState.DISPATCHING, "starting native workers", None),
            WorkloadProgressPhase.CHECKPOINTING: (
                JobLifecycleState.CHECKPOINTING,
                "writing checkpoint before releasing capacity",
                None,
            ),
            WorkloadProgressPhase.CANCELLING: (JobLifecycleState.CANCELLING, "releasing workload capacity", None),
            WorkloadProgressPhase.QUOTA_BLOCKED: (
                JobLifecycleState.BLOCKED,
                "capacity request blocked by quota",
                diagnostic,
            ),
        }
        if phase in simple:
            return JobLifecycleUpdate(simple[phase][0], scope, simple[phase][1], simple[phase][2])
        if phase is WorkloadProgressPhase.WAITING_FOR_CAPACITY:
            msg = "queued in GCP's capacity queue" if progress.capacity.waiting_workers else "waiting for GCP capacity"
            return JobLifecycleUpdate(JobLifecycleState.QUEUED, scope, f"{ready} | {msg}")
        if phase is WorkloadProgressPhase.PROVISIONING:
            if not progress.capacity.provisioning_workers:
                return JobLifecycleUpdate(JobLifecycleState.PROVISIONING, scope, ready)
            target_alloc = f"the {_ATOMIC_ALLOCATION}" if placement is PlacementMode.ATOMIC else allocation
            return JobLifecycleUpdate(
                JobLifecycleState.PROVISIONING, scope, f"{ready} | GCP is provisioning {target_alloc}"
            )
        if phase is WorkloadProgressPhase.NATIVE_WORKERS_CONNECTING:
            observed = progress.capacity.observed_tpu_vms
            detail = (
                f"GCP reported {_tpu_vm_count(observed)}; native workers are connecting"
                if observed is not None
                else "capacity allocated; native workers are connecting"
            )
            return JobLifecycleUpdate(JobLifecycleState.CONNECTING, scope, f"{ready} | {detail}")
        if phase is WorkloadProgressPhase.RUNNING:
            if progress.capacity.ready_workers >= required:
                summary: str | None = None
            elif progress.capacity.lost_workers > 0:
                summary = f"{ready} | {worker_count(progress.capacity.lost_workers)} unreachable (checking health)"
            elif self._user_output_started:
                summary = f"{ready} | worker heartbeat lost (checking health)"
            else:
                summary = ready
            return JobLifecycleUpdate(JobLifecycleState.RUNNING, scope, summary)
        if phase is WorkloadProgressPhase.PREEMPTED:
            lost = progress.capacity.lost_workers
            head = f"Spot capacity lost: {worker_count(lost)}" if lost else "Spot capacity lost"
            return JobLifecycleUpdate(
                JobLifecycleState.PREEMPTED, scope, f"{head} | re-requesting {worker_count(required)}", diagnostic
            )
        if phase is WorkloadProgressPhase.PROVIDER_FAILURE:
            if is_acquisition_backoff_reason(progress.scheduling_reason):
                return JobLifecycleUpdate(
                    JobLifecycleState.BLOCKED,
                    scope,
                    "capacity requests keep failing; the plane is backing off before asking again",
                    progress.scheduling_reason,
                )
            retry = progress.retry
            attempt = f" (attempt {retry.attempts})" if retry is not None and retry.attempts else ""
            return JobLifecycleUpdate(
                JobLifecycleState.BLOCKED,
                scope,
                f"capacity request rejected; the plane is retrying{attempt}",
                diagnostic,
            )
        if phase is WorkloadProgressPhase.QUEUE_ADMISSION_DENIED:
            target = progress.queue_admission_denial
            denial_scope = worker_request(None if target is None else target.accelerator_type, required)
            if target is not None:
                denial_scope = f"{denial_scope} | {target.zone}"
            return JobLifecycleUpdate(
                JobLifecycleState.BLOCKED,
                denial_scope,
                "GCP denied queue admission; no queued resource was created",
                diagnostic,
            )
        if phase is WorkloadProgressPhase.TERMINAL:
            if progress.workload_state is WorkloadState.SUCCEEDED:
                return JobLifecycleUpdate(JobLifecycleState.SUCCEEDED, scope, None)
            if progress.workload_state is WorkloadState.FAILED:
                return JobLifecycleUpdate(JobLifecycleState.FAILED, scope, "job failed", progress.failure_reason)
            if progress.workload_state is WorkloadState.CANCELLED:
                return JobLifecycleUpdate(JobLifecycleState.CANCELLED, scope, "job cancelled")
            raise AssertionError(
                f"workload progress for {progress.workload_id!r} is terminal with {progress.workload_state.value!r}"
            )
        raise AssertionError(f"unhandled workload progress phase {phase.value!r}")

    _terminal_workload_update = staticmethod(terminal_workload_update)
    _fallback_update = staticmethod(running_workload_update)

    @staticmethod
    def _fallback_or_terminal_update(workload: WorkloadRecord) -> JobLifecycleUpdate:
        return (
            terminal_workload_update(workload)
            if workload.state in TERMINAL_STATES
            else running_workload_update(workload)
        )


class _SdkJobBackend:
    """Adapt synchronous workload operations to the callable job protocol."""

    def __init__(
        self,
        client: EyvanClient,
        *,
        terminal_output: JobTerminalOutput,
        queue_admission_recorder: QueueAdmissionDenialRecorder | None,
    ) -> None:
        self.client = client
        self._terminal_output = terminal_output
        self._queue_admission_recorder = queue_admission_recorder
        self._terminal_result_uris: dict[str, str | None] = {}

    def _record(self, workload: WorkloadRecord) -> WorkloadRecord:
        if self._queue_admission_recorder is not None:
            self._queue_admission_recorder.record_workload(workload)
        return workload

    def _record_terminal_result_uri(self, workload: WorkloadRecord) -> None:
        self._terminal_result_uris.pop(workload.id, None)
        if workload.state is not WorkloadState.SUCCEEDED:
            return
        execution = workload.spec.execution
        self._terminal_result_uris[workload.id] = (
            execution.result_uri if isinstance(execution, CallableExecution) else None
        )
        while len(self._terminal_result_uris) > _MAX_CACHED_TERMINAL_RESULT_URIS:
            self._terminal_result_uris.pop(next(iter(self._terminal_result_uris)), None)

    def consume_terminal_result_uri(self, job_id: str) -> str | None | object:
        return self._terminal_result_uris.pop(job_id, _UNSET_TERMINAL_RESULT_URI)

    def _finalize(self, workload: WorkloadRecord) -> JobCompletion:
        self._record_terminal_result_uri(workload)
        self._record(workload)
        return JobCompletion(
            state=workload.state,
            succeeded=workload.state is WorkloadState.SUCCEEDED,
            message=workload.failure_reason or workload.scheduling_reason,
        )

    def wait(self, job_id: str, timeout: float | None = None) -> JobCompletion:
        return self._finalize(self.client.wait_workload(job_id, timeout=timeout))

    def wait_with_reclaim_updates(self, job_id: str, timeout: float | None = None) -> JobCompletion:
        last_message: str | None = None

        def on_update(workload: WorkloadRecord) -> None:
            nonlocal last_message
            if (message := format_reclaim_status(workload)) is not None and message != last_message:
                self._terminal_output.note(message)
                last_message = message

        return self._finalize(self.client.wait_workload(job_id, timeout=timeout, on_update=on_update))

    def wait_with_progress(self, job_id: str, timeout: float | None = None) -> JobCompletion:
        renderer = _CallableProgressRenderer(self.client, self._terminal_output, self._queue_admission_recorder)
        try:
            workload = self.client.wait_workload(job_id, timeout=timeout, on_update=renderer)
        except KeyboardInterrupt:
            self._terminal_output.settle()
            self._terminal_output.detached(job_id)
            raise SystemExit(EXIT_DETACHED) from None
        finally:
            self._terminal_output.settle()
        return self._finalize(workload)

    def status(self, job_id: str) -> WorkloadState:
        return self._record(self.client.get_workload(job_id)).state

    def logs(self, job_id: str) -> str:
        return self.client.workload_logs(job_id)

    def cancel(self, job_id: str) -> WorkloadRecord:
        return self._record(self.client.workload_action(job_id, "cancel"))


class EyvanCallableSubmitter(tp.Generic[R]):
    """Submit unsigned decorator invocations through the standalone Eyvan HTTP API."""

    def __init__(
        self,
        client: EyvanClient,
        artifact_store: ArtifactStore,
        *,
        signing_key: bytes | None = None,
        terminal_output: JobTerminalOutput | None = None,
        queue_admission_cache: AutoscaleConfigCache | None = None,
    ) -> None:
        reject_remote_callable_signing_key(signing_key)
        self.client = client
        self.artifact_store = artifact_store
        self._terminal_output = terminal_output if terminal_output is not None else JobTerminalOutput()
        recorder = None if queue_admission_cache is None else QueueAdmissionDenialRecorder(queue_admission_cache)
        self._backend = _SdkJobBackend(client, terminal_output=self._terminal_output, queue_admission_recorder=recorder)

    def _reserved_substitute(self, request: CallableSubmission, error: EyvanHTTPError) -> CapacityClass | None:
        if getattr(request.tpu, "capacity_class_explicit", True) or error.status_code != 409:
            return None
        try:
            pools = self.client.list_capacity(
                org_id=request.org_id, project_id=request.project_id, accelerator_type=request.tpu.type, legacy_only=True
            )
        except (EyvanHTTPError, EyvanUnavailableError):
            return None
        offered = {pool.capacity_class for pool in pools if pool.fleet == request.fleet and pool.enabled}
        if request.tpu.capacity_class in offered:
            return None
        return CapacityClass.RESERVED if CapacityClass.RESERVED in offered else _existing_hardware_class(error, request)

    def _fleet_owning_pool(self, request: CallableSubmission) -> str | None:
        try:
            pools = self.client.list_capacity(org_id=request.org_id, project_id=request.project_id, legacy_only=True)
        except (EyvanHTTPError, EyvanUnavailableError):
            return None
        owners = {pool.fleet for pool in pools if pool.pool == request.fleet and pool.fleet != request.fleet}
        return owners.pop() if len(owners) == 1 else None

    def _create_workload(self, request: CallableSubmission, key: str) -> WorkloadRecord:
        tpu = request.tpu
        execution = CallableExecution(
            artifact_uri=request.artifact.uri,
            sha256=request.artifact.sha256,
            python=request.artifact.python,
            format_version=request.artifact.format_version,
            signature=request.artifact.signature,
            result_uri=request.result_uri,
            workspace_uri=request.workspace_uri,
            workspace_sha256=request.workspace_sha256,
            workspace_signature=request.workspace_signature,
        )

        def submit(capacity_class: CapacityClass, idempotency_key: str) -> WorkloadRecord:
            metadata: dict[str, tp.Any] = {"eyvan_invocation_id": request.invocation_id}
            if isinstance(vm_image := getattr(tpu, "vm_image", None), str) and vm_image:
                metadata["eyvan_requested_vm_image"] = vm_image
            return self.client.submit_pool_callable(
                request.fleet,
                tpu.type,
                execution,
                org_id=request.org_id,
                project_id=request.project_id,
                pods=tpu.pods,
                capacity_class=capacity_class,
                capacity=request.capacity,
                capacity_fingerprint=request.capacity_fingerprint,
                name=request.callable_name[:200],
                metadata=metadata,
                secret_mounts=tpu.secret_mounts,
                max_retries=tpu.max_retries,
                max_failure_retries=tpu.max_failure_retries,
                max_preemption_retries=tpu.max_preemption_retries,
                checkpointable=tpu.checkpointable,
                checkpoint_hook=tpu.checkpoint_hook,
                checkpoint_output_uri=tpu.checkpoint_output_uri,
                checkpoint_grace_seconds=getattr(tpu, "reclaim_grace_seconds", DEFAULT_RECLAIM_GRACE_SECONDS),
                reclaim_policy=getattr(tpu, "reclaim_policy", None),
                can_submit_children=tpu.can_submit_children,
                dependencies=tuple(tpu.dependencies),
                atomic=getattr(tpu, "atomic", False),
                tpu_chips=getattr(tpu, "chip_request", None),
                setup=getattr(tpu, "setup_request", None),
                cross_region_transfer_policy=getattr(tpu, "cross_region_transfer_policy", None),
                idempotency_key=idempotency_key,
            )

        try:
            return submit(tpu.capacity_class, key)
        except EyvanHTTPError as error:
            if (
                request.capacity is not None
                or _placement_error(error, config=tpu) is not None
                or (substitute := self._reserved_substitute(request, error)) is None
            ):
                raise
            self._terminal_output.note(
                f"fleet {request.fleet} offers {tpu.type} only as {substitute.value} capacity, "
                f"not {tpu.capacity_class.value}; running there because no capacity_class was set "
                f"(set capacity_class explicitly to require {tpu.capacity_class.value})"
            )
            return submit(substitute, f"{key}:{substitute.value}")

    def submit_callable(self, request: CallableSubmission) -> EyvanJob[R]:
        """Create a callable workload and bind its durable result reader."""

        reject_remote_callable_signature(request.artifact.signature)
        try:
            workload = self._create_workload(request, request.invocation_id)
        except EyvanHTTPError as error:
            placement_error = _placement_error(error, config=request.tpu)
            if placement_error is None:
                raise
            if request.capacity is not None or placement_error.available_accelerator_types:
                raise placement_error from None
            owner = self._fleet_owning_pool(request)
            if owner is None:
                raise placement_error from None
            self._terminal_output.note(
                f"{request.fleet} is a pool of fleet {owner}, not a fleet; submitting to {owner} "
                f'(use init(fleet="{owner}") to name it directly)'
            )
            request = replace(request, fleet=owner)
            try:
                workload = self._create_workload(request, f"{request.invocation_id}:fleet")
            except EyvanHTTPError as retry_error:
                if (retried := _placement_error(retry_error, config=request.tpu)) is not None:
                    raise retried from None
                raise

        self._terminal_output.submission(
            JobSubmissionReceipt(
                workload_id=workload.id,
                fleet=request.fleet,
                resource_shape=worker_request(request.tpu.type, request.tpu.pods),
                atomic=getattr(request.tpu, "atomic", False),
            )
        )
        workload_execution = workload.spec.execution
        result_uri = (
            workload_execution.result_uri if isinstance(workload_execution, CallableExecution) else request.result_uri
        )

        def read_result(uri: str) -> R:
            resolved_uri = self._backend.consume_terminal_result_uri(workload.id)
            if resolved_uri is _UNSET_TERMINAL_RESULT_URI:
                current_exec = self.client.get_workload(workload.id).spec.execution
                if isinstance(current_exec, CallableExecution) and current_exec.result_uri:
                    uri = current_exec.result_uri
            elif isinstance(resolved_uri, str) and resolved_uri:
                uri = resolved_uri
            return tp.cast(R, load_result(self.artifact_store.read(uri)))

        return EyvanJob(
            id=workload.id,
            result_uri=result_uri or request.result_uri,
            backend=self._backend,
            result_reader=read_result,
            progress_waiter=self._backend.wait_with_progress,
        )


__all__ = ("EyvanCallableSubmitter",)
