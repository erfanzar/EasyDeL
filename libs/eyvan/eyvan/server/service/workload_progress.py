# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed, read-only autoscaling progress for one workload."""

from __future__ import annotations

from dataclasses import dataclass

from eyvan.capacity import PENDING_CAPACITY_STATUSES, QUEUED_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.acquisition_backoff import is_acquisition_backoff_reason
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.domain.models import PlacementMode
from eyvan.records import (
    ACQUISITION_EXHAUSTED_SCHEDULING_REASON,
    AutoscaleBlockReason,
    CapacityRetryProgress,
    CellRecord,
    CellState,
    OutboxRecord,
    OutboxState,
    Principal,
    WorkloadCapacityPhaseProgress,
    WorkloadCapacityRequest,
    WorkloadCapacitySummary,
    WorkloadPoolProgress,
    WorkloadProgress,
    WorkloadProgressPhase,
    WorkloadRecord,
    WorkloadState,
    candidate_pool_templates,
    scale_resources,
)
from eyvan.server.persistence.base import Repository
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.provider_diagnostics import safe_provider_diagnostic
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

_POOL_LABEL = "eyvan_pool"
_POOL_TEMPLATE_LABEL = "eyvan_pool_template"
_ACTIVE_PROVIDER_PHASES = frozenset({CapacityStatus.ACTIVE, CapacityStatus.EXECUTION_CONNECTING})
_DIRECT_STATE_PHASE = {
    WorkloadState.CANCELLING: WorkloadProgressPhase.CANCELLING,
    WorkloadState.CHECKPOINTING: WorkloadProgressPhase.CHECKPOINTING,
    WorkloadState.RUNNING: WorkloadProgressPhase.RUNNING,
    WorkloadState.DISPATCHING: WorkloadProgressPhase.DISPATCHING,
}


@dataclass(frozen=True, slots=True)
class WorkloadProgressResolver:
    """Resolve a workload's exact physical capacity request and current supply."""

    service: ControlPlaneService
    repository: Repository

    async def resolve(self, principal: Principal, workload_id: str) -> WorkloadProgress:
        """Return one authorized workload's pool, capacity, and retry progress."""

        workload = await self.service.get_workload(principal, workload_id)
        pool_id = workload.spec.required_labels.get(_POOL_LABEL)
        async with self.repository.transaction() as tx:
            pool = None if pool_id is None else await tx.get_capacity_pool(pool_id)
            request_cells = await tx.list_cells_for_autoscale_request(workload.id)
            cells_by_id = {c.id: c for c in request_cells}
            for lease in await tx.list_leases(workload_id=workload.id):
                if lease.state in ACTIVE_LEASE_STATES and (cell := await tx.get_cell(lease.cell_id)) is not None:
                    cells_by_id[cell.id] = cell

            if workload.spec.placement is PlacementMode.ELASTIC:
                fleet_cells = await tx.list_cells()
                fleet_leases = await tx.list_leases()
                leased_any = frozenset(lease.cell_id for lease in fleet_leases if lease.state in ACTIVE_LEASE_STATES)
                leased_own = frozenset(
                    lease.cell_id
                    for lease in fleet_leases
                    if lease.state in ACTIVE_LEASE_STATES and lease.workload_id == workload.id
                )
                matching_cells = tuple(
                    sorted(
                        _elastic_pack_candidates(workload, pool_id, fleet_cells, leased_any, leased_own),
                        key=lambda c: c.id,
                    )
                )
            else:
                matching_cells = tuple(
                    c
                    for c in sorted(cells_by_id.values(), key=lambda c: c.id)
                    if _matches_workload_capacity(c, workload, pool_id)
                )

            leading = _leading_pool_id(matching_cells, pool_id)
            if leading is not None and leading != pool_id:
                pool = await tx.get_capacity_pool(leading) or pool
            commands = await tx.list_outbox_for_aggregates(
                "cell", {c.id: c.generation for c in matching_cells}, topic="capacity.apply"
            )
            reports = await tx.list_progress_reports(workload.id)

        capacity = _capacity_summary(matching_cells)
        retry = _with_lost_cell_diagnostic(_capacity_retry(matching_cells, commands), matching_cells)
        per_cell = workload.spec.resources_per_cell
        return WorkloadProgress(
            workload_id=workload.id,
            workload_state=workload.state,
            phase=_phase(workload, capacity, retry),
            scheduling_reason=(
                ACQUISITION_EXHAUSTED_SCHEDULING_REASON
                if workload.autoscale_block_reason is AutoscaleBlockReason.CAPACITY_ACQUISITION_EXHAUSTED
                else workload.scheduling_reason
            ),
            failure_reason=workload.failure_reason,
            autoscale_block_reason=workload.autoscale_block_reason,
            queue_admission_denial=workload.queue_admission_denial,
            request=WorkloadCapacityRequest(
                cells=workload.spec.cell_group_count,
                workers_per_cell=workload.spec.worker_count,
                resources_per_cell=per_cell,
                total_resources=scale_resources(per_cell, workload.spec.cell_group_count),
            ),
            pool=(
                None
                if pool is None
                else WorkloadPoolProgress(
                    id=pool.id,
                    fleet_name=pool.fleet_name,
                    node_type=pool.node_type,
                    provider=pool.provider,
                    provider_project=pool.provider_project,
                    region=pool.region,
                    zone=pool.zone,
                    accelerator_type=pool.accelerator_type,
                    capacity_class=pool.capacity_class,
                )
            ),
            capacity=capacity,
            retry=retry,
            user_progress=tuple(r for r in reports if r.attempt == workload.attempt),
        )


def _matches_workload_capacity(cell: CellRecord, workload: WorkloadRecord, pool_id: str | None) -> bool:
    if pool_id is None or cell.state is CellState.DELETED or cell.worker_count != workload.spec.worker_count:
        return False
    candidates = candidate_pool_templates(workload.spec.required_labels) or {pool_id: None}
    if cell.pool_id not in candidates:
        return False
    template = candidates[cell.pool_id]
    return template is None or cell.labels.get(_POOL_TEMPLATE_LABEL) == template


def _elastic_pack_candidates(
    workload: WorkloadRecord,
    pool_id: str | None,
    cells: tuple[CellRecord, ...] | list[CellRecord],
    leased_by_anyone: frozenset[str],
    leased_by_workload: frozenset[str],
) -> tuple[CellRecord, ...]:
    if pool_id is None:
        return ()
    need = workload.spec.worker_count
    candidates = candidate_pool_templates(workload.spec.required_labels) or {pool_id: None}
    own: list[CellRecord] = []
    warm: list[CellRecord] = []
    for cell in cells:
        if cell.pool_id not in candidates or cell.state is CellState.DELETED or cell.worker_count > need:
            continue
        template = candidates[cell.pool_id]
        if template is not None and cell.labels.get(_POOL_TEMPLATE_LABEL) != template:
            continue
        if cell.id in leased_by_workload:
            own.append(cell)
        elif cell.id not in leased_by_anyone:
            if cell.autoscale_request_workload_id == workload.id:
                own.append(cell)
            elif cell.state is CellState.READY and cell.autoscale_request_workload_id is None:
                warm.append(cell)
    remaining = need - sum(c.worker_count for c in own)
    ordered = sorted(warm, key=lambda c: (-c.worker_count, c.id))
    packs: dict[int, tuple[int, ...]] = {0: ()}
    for idx, cell in enumerate(ordered):
        for total, members in tuple(packs.items()):
            combined = total + cell.worker_count
            if combined <= remaining:
                prev = packs.get(combined)
                if prev is None or len(members) + 1 < len(prev):
                    packs[combined] = (*members, idx)
    return (*own, *(ordered[i] for i in packs[max(packs)]))


def _is_provisioning(cell: CellRecord) -> bool:
    return (
        cell.state is CellState.REGISTERING
        and cell.provider_phase is not None
        and cell.provider_phase is not CapacityStatus.REQUESTING
        and cell.provider_phase in PENDING_CAPACITY_STATUSES
        and cell.provider_phase not in QUEUED_CAPACITY_STATUSES
    )


def _capacity_summary(cells: tuple[CellRecord, ...]) -> WorkloadCapacitySummary:
    grouped: dict[tuple[CellState, CapacityStatus | None], tuple[int, int]] = {}
    counts = dict.fromkeys(("ready", "requesting", "waiting", "provisioning", "lost"), (0, 0))
    for cell in cells:
        wc = cell.worker_count
        key = (cell.state, cell.provider_phase)
        pc, pw = grouped.get(key, (0, 0))
        grouped[key] = (pc + 1, pw + wc)
        for bucket, active in (
            ("ready", cell.state is CellState.READY),
            ("requesting", cell.provider_phase is CapacityStatus.REQUESTING),
            ("waiting", cell.provider_phase in QUEUED_CAPACITY_STATUSES),
            ("provisioning", _is_provisioning(cell)),
            ("lost", cell.state is CellState.UNAVAILABLE or cell.provider_phase is CapacityStatus.PROVIDER_ERROR),
        ):
            if active:
                bc, bw = counts[bucket]
                counts[bucket] = (bc + 1, bw + wc)
    phases = tuple(
        WorkloadCapacityPhaseProgress(state=s, provider_phase=p, cells=cc, workers=wc)
        for (s, p), (cc, wc) in sorted(
            grouped.items(), key=lambda kv: (kv[0][0].value, "" if kv[0][1] is None else kv[0][1].value)
        )
    )
    return WorkloadCapacitySummary(
        active_cells=len(cells),
        active_workers=sum(c.worker_count for c in cells),
        ready_cells=counts["ready"][0],
        ready_workers=counts["ready"][1],
        requesting_cells=counts["requesting"][0],
        requesting_workers=counts["requesting"][1],
        waiting_cells=counts["waiting"][0],
        waiting_workers=counts["waiting"][1],
        provisioning_cells=counts["provisioning"][0],
        provisioning_workers=counts["provisioning"][1],
        lost_cells=counts["lost"][0],
        lost_workers=counts["lost"][1],
        observed_tpu_vms=_observed_tpu_vms(cells),
        phases=phases,
    )


def _leading_pool_id(cells: tuple[CellRecord, ...], first_choice: str | None) -> str | None:
    def progress(cell: CellRecord) -> int:
        if cell.state is CellState.READY:
            return 4
        if _is_provisioning(cell) or cell.provider_phase in _ACTIVE_PROVIDER_PHASES:
            return 3
        if cell.provider_phase in QUEUED_CAPACITY_STATUSES:
            return 2
        return 1 if cell.provider_phase is CapacityStatus.REQUESTING else 0

    ranked = [(progress(c), c.pool_id == first_choice, c.pool_id) for c in cells if c.pool_id]
    return first_choice if not ranked or max(ranked)[0] == 0 else max(ranked)[2]


def _observed_tpu_vms(cells: tuple[CellRecord, ...]) -> int | None:
    if not cells or any(c.observed_tpu_vms is None for c in cells):
        return None
    return sum(c.observed_tpu_vms or 0 for c in cells)


def _capacity_retry(cells: tuple[CellRecord, ...], commands: list[OutboxRecord]) -> CapacityRetryProgress | None:
    gen_by_cell = {c.id: c.generation for c in cells}
    relevant = [
        cmd
        for cmd in commands
        if cmd.topic == "capacity.apply"
        and cmd.aggregate_type == "cell"
        and gen_by_cell.get(cmd.aggregate_id) == cmd.generation
    ]
    if not relevant:
        return None
    cmd = max(relevant, key=lambda c: (c.updated_at, c.created_at, c.id))
    return CapacityRetryProgress(
        state=cmd.state,
        attempts=cmd.attempts,
        next_attempt_at=cmd.available_at if cmd.state is OutboxState.FAILED else None,
        diagnostic=safe_provider_diagnostic(cmd.last_error),
        failure_code=cmd.failure_code,
    )


def _with_lost_cell_diagnostic(
    retry: CapacityRetryProgress | None,
    cells: tuple[CellRecord, ...],
) -> CapacityRetryProgress | None:
    if retry is None or retry.diagnostic is not None:
        return retry
    lost = [
        c
        for c in cells
        if (c.state is CellState.UNAVAILABLE or c.provider_phase is CapacityStatus.PROVIDER_ERROR)
        and c.unavailable_detail
    ]
    if not lost:
        return retry
    newest = max(lost, key=lambda c: (c.updated_at, c.id))
    diag = safe_provider_diagnostic(newest.unavailable_detail)
    if diag is None:
        return retry
    return retry.model_copy(
        update={"diagnostic": diag, "failure_code": retry.failure_code or newest.provider_failure_code}
    )


def _phase(
    workload: WorkloadRecord,
    capacity: WorkloadCapacitySummary,
    retry: CapacityRetryProgress | None,
) -> WorkloadProgressPhase:
    denied = workload.autoscale_block_reason is AutoscaleBlockReason.QUEUE_ADMISSION_DENIED
    if workload.state in TERMINAL_WORKLOAD_STATES:
        return WorkloadProgressPhase.QUEUE_ADMISSION_DENIED if denied else WorkloadProgressPhase.TERMINAL
    if direct := _DIRECT_STATE_PHASE.get(workload.state):
        return direct
    phase_set = {entry.provider_phase for entry in capacity.phases}
    active_progress = bool(
        capacity.waiting_workers
        or capacity.provisioning_workers
        or capacity.ready_workers
        or (phase_set & _ACTIVE_PROVIDER_PHASES)
    )
    if denied and not (capacity.requesting_workers or active_progress):
        return WorkloadProgressPhase.QUEUE_ADMISSION_DENIED
    if workload.preemption_id is not None:
        return WorkloadProgressPhase.PREEMPTED
    if workload.state is WorkloadState.LEASED:
        return WorkloadProgressPhase.WAITING_FOR_DISPATCH
    if workload.autoscale_block_reason is AutoscaleBlockReason.SHARED_TPU_QUOTA:
        return WorkloadProgressPhase.QUOTA_BLOCKED
    if workload.autoscale_block_reason is AutoscaleBlockReason.CAPACITY_ACQUISITION_EXHAUSTED:
        return WorkloadProgressPhase.PROVIDER_FAILURE
    if workload.state is WorkloadState.ADMITTED:
        return WorkloadProgressPhase.WAITING_FOR_SCHEDULER
    if capacity.ready_workers >= workload.spec.cell_group_count * workload.spec.worker_count:
        return WorkloadProgressPhase.READY_FOR_DISPATCH
    if is_acquisition_backoff_reason(workload.scheduling_reason) and not active_progress:
        return WorkloadProgressPhase.PROVIDER_FAILURE
    if capacity.requesting_workers:
        return WorkloadProgressPhase.REQUESTING_CAPACITY
    if CapacityStatus.EXECUTION_CONNECTING in phase_set:
        return WorkloadProgressPhase.NATIVE_WORKERS_CONNECTING
    if CapacityStatus.ACTIVE in phase_set:
        return WorkloadProgressPhase.CAPACITY_ALLOCATED
    if capacity.provisioning_workers:
        return WorkloadProgressPhase.PROVISIONING
    if capacity.waiting_workers:
        return WorkloadProgressPhase.WAITING_FOR_CAPACITY
    if CapacityStatus.HALTED_QUOTA in phase_set:
        return WorkloadProgressPhase.QUOTA_BLOCKED
    if retry is not None and retry.failure_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED:
        return WorkloadProgressPhase.QUEUE_ADMISSION_DENIED
    if capacity.lost_workers or (retry is not None and retry.diagnostic is not None):
        return WorkloadProgressPhase.PROVIDER_FAILURE
    return WorkloadProgressPhase.WAITING_FOR_AUTOSCALER


__all__ = ("WorkloadProgressResolver",)
