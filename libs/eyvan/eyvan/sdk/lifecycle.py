# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared workload-state to lifecycle-update mapping for SDK and CLI waiters."""

from __future__ import annotations

from eyvan.records import AutoscaleBlockReason, WorkloadRecord, WorkloadState
from eyvan.sdk.job_receipt import JobLifecycleState, JobLifecycleUpdate

TERMINAL_STATES = frozenset({WorkloadState.SUCCEEDED, WorkloadState.FAILED, WorkloadState.CANCELLED})

_RUNNING_MAP: dict[WorkloadState, tuple[JobLifecycleState, str | None]] = {
    WorkloadState.PENDING: (JobLifecycleState.QUEUED, "waiting for matching capacity"),
    WorkloadState.ADMITTED: (JobLifecycleState.QUEUED, "admitted | waiting for a capacity lease"),
    WorkloadState.LEASED: (JobLifecycleState.DISPATCHING, "capacity leased | waiting for dispatch"),
    WorkloadState.DISPATCHING: (JobLifecycleState.DISPATCHING, "starting native workers"),
    WorkloadState.RUNNING: (JobLifecycleState.RUNNING, None),
    WorkloadState.CHECKPOINTING: (JobLifecycleState.CHECKPOINTING, "writing checkpoint before releasing capacity"),
    WorkloadState.CANCELLING: (JobLifecycleState.CANCELLING, "releasing workload capacity"),
}


def worker_count(count: int) -> str:
    return f"{count} worker" if count == 1 else f"{count} workers"


def worker_request(accelerator_type: str | None, workers: int) -> str:
    counted = worker_count(workers)
    return counted if accelerator_type is None else f"{accelerator_type} x {counted}"


def terminal_workload_update(workload: WorkloadRecord) -> JobLifecycleUpdate:
    if workload.autoscale_block_reason is AutoscaleBlockReason.QUEUE_ADMISSION_DENIED:
        target = workload.queue_admission_denial
        required_workers = workload.spec.cell_group_count * workload.spec.worker_count
        scope = worker_request(None if target is None else target.accelerator_type, required_workers)
        if target is not None:
            scope = f"{scope} | {target.zone}"
        return JobLifecycleUpdate(
            JobLifecycleState.BLOCKED,
            scope,
            "GCP denied queue admission; no queued resource was created",
            workload.failure_reason,
        )
    if workload.state is WorkloadState.SUCCEEDED:
        return JobLifecycleUpdate(JobLifecycleState.SUCCEEDED, None, None)
    if workload.state is WorkloadState.FAILED:
        return JobLifecycleUpdate(JobLifecycleState.FAILED, None, "job failed", workload.failure_reason)
    if workload.state is WorkloadState.CANCELLED:
        return JobLifecycleUpdate(JobLifecycleState.CANCELLED, None, "job cancelled")
    raise AssertionError(f"workload {workload.id!r} is not terminal: {workload.state.value!r}")


def running_workload_update(workload: WorkloadRecord) -> JobLifecycleUpdate:
    entry = _RUNNING_MAP.get(workload.state)
    if entry is None:
        raise AssertionError(f"workload {workload.id!r} has no fallback lifecycle update: {workload.state.value!r}")
    return JobLifecycleUpdate(entry[0], None, entry[1])


def workload_lifecycle_update(workload: WorkloadRecord) -> JobLifecycleUpdate:
    return terminal_workload_update(workload) if workload.state in TERMINAL_STATES else running_workload_update(workload)


__all__ = (
    "TERMINAL_STATES",
    "running_workload_update",
    "terminal_workload_update",
    "worker_count",
    "worker_request",
    "workload_lifecycle_update",
)
