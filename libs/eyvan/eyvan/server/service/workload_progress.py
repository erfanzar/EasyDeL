# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed, read-only autoscaling progress for one workload."""

from __future__ import annotations

from dataclasses import dataclass

from eyvan import records as rec
from eyvan.capacity import PENDING_CAPACITY_STATUSES, QUEUED_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.acquisition_backoff import is_acquisition_backoff_reason
from eyvan.capacity.drivers.base import CapacityProviderFailureCode
from eyvan.domain.models import PlacementMode
from eyvan.server.persistence.base import Repository
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.provider_diagnostics import safe_provider_diagnostic
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

_POOL_LABEL = "eyvan_pool"
_POOL_TEMPLATE_LABEL = "eyvan_pool_template"
_ACTIVE_PHASES = frozenset({CapacityStatus.ACTIVE, CapacityStatus.EXECUTION_CONNECTING})
_WS = rec.WorkloadState
_WP = rec.WorkloadProgressPhase
_CS = rec.CellState
_BR = rec.AutoscaleBlockReason
_DIRECT_PHASE = {
    _WS.CANCELLING: _WP.CANCELLING,
    _WS.CHECKPOINTING: _WP.CHECKPOINTING,
    _WS.RUNNING: _WP.RUNNING,
    _WS.DISPATCHING: _WP.DISPATCHING,
}


def _matches_pool_template(cell: rec.CellRecord, candidates: dict[str, str | None]) -> bool:
    if cell.pool_id not in candidates or cell.state is _CS.DELETED:
        return False
    tmpl = candidates[cell.pool_id]
    return tmpl is None or cell.labels.get(_POOL_TEMPLATE_LABEL) == tmpl


@dataclass(frozen=True, slots=True)
class WorkloadProgressResolver:
    """Resolve a workload's exact physical capacity request and current supply."""

    service: ControlPlaneService
    repository: Repository

    async def resolve(self, principal: rec.Principal, workload_id: str) -> rec.WorkloadProgress:
        wl = await self.service.get_workload(principal, workload_id)
        pool_id = wl.spec.required_labels.get(_POOL_LABEL)
        async with self.repository.transaction() as tx:
            pool = None if pool_id is None else await tx.get_capacity_pool(pool_id)
            cells_by_id = {c.id: c for c in await tx.list_cells_for_autoscale_request(wl.id)}
            for lease in await tx.list_leases(workload_id=wl.id):
                if lease.state in ACTIVE_LEASE_STATES and (cell := await tx.get_cell(lease.cell_id)) is not None:
                    cells_by_id[cell.id] = cell
            if wl.spec.placement is PlacementMode.ELASTIC:
                fleet_cells = await tx.list_cells()
                fleet_leases = await tx.list_leases()
                leased_any = frozenset(ls.cell_id for ls in fleet_leases if ls.state in ACTIVE_LEASE_STATES)
                leased_own = frozenset(
                    ls.cell_id for ls in fleet_leases if ls.state in ACTIVE_LEASE_STATES and ls.workload_id == wl.id
                )
                matched = tuple(
                    sorted(
                        _elastic_pack_candidates(wl, pool_id, fleet_cells, leased_any, leased_own), key=lambda c: c.id
                    )
                )
            else:
                cands = rec.candidate_pool_templates(wl.spec.required_labels) or ({pool_id: None} if pool_id else {})
                matched = tuple(
                    c
                    for c in sorted(cells_by_id.values(), key=lambda c: c.id)
                    if pool_id is not None
                    and c.worker_count == wl.spec.worker_count
                    and _matches_pool_template(c, cands)
                )
            leading = _leading_pool_id(matched, pool_id)
            if leading is not None and leading != pool_id:
                pool = await tx.get_capacity_pool(leading) or pool
            commands = await tx.list_outbox_for_aggregates(
                "cell", {c.id: c.generation for c in matched}, topic="capacity.apply"
            )
            reports = await tx.list_progress_reports(wl.id)

        capacity = _capacity_summary(matched)
        retry = _with_lost_cell_diagnostic(_capacity_retry(matched, commands), matched)
        per_cell = wl.spec.resources_per_cell
        return rec.WorkloadProgress(
            workload_id=wl.id,
            workload_state=wl.state,
            phase=_phase(wl, capacity, retry),
            scheduling_reason=(
                rec.ACQUISITION_EXHAUSTED_SCHEDULING_REASON
                if wl.autoscale_block_reason is _BR.CAPACITY_ACQUISITION_EXHAUSTED
                else wl.scheduling_reason
            ),
            failure_reason=wl.failure_reason,
            autoscale_block_reason=wl.autoscale_block_reason,
            queue_admission_denial=wl.queue_admission_denial,
            request=rec.WorkloadCapacityRequest(
                cells=wl.spec.cell_group_count,
                workers_per_cell=wl.spec.worker_count,
                resources_per_cell=per_cell,
                total_resources=rec.scale_resources(per_cell, wl.spec.cell_group_count),
            ),
            pool=(
                None
                if pool is None
                else rec.WorkloadPoolProgress(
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
            user_progress=tuple(r for r in reports if r.attempt == wl.attempt),
        )


def _elastic_pack_candidates(
    wl: rec.WorkloadRecord,
    pool_id: str | None,
    cells: tuple[rec.CellRecord, ...] | list[rec.CellRecord],
    leased_any: frozenset[str],
    leased_own: frozenset[str],
) -> tuple[rec.CellRecord, ...]:
    if pool_id is None:
        return ()
    need = wl.spec.worker_count
    cands = rec.candidate_pool_templates(wl.spec.required_labels) or {pool_id: None}
    own = []
    warm = []
    for cell in cells:
        if cell.worker_count > need or not _matches_pool_template(cell, cands):
            continue
        if cell.id in leased_own or (cell.id not in leased_any and cell.autoscale_request_workload_id == wl.id):
            own.append(cell)
        elif cell.id not in leased_any and cell.state is _CS.READY and cell.autoscale_request_workload_id is None:
            warm.append(cell)
    remaining = need - sum(c.worker_count for c in own)
    ordered = sorted(warm, key=lambda c: (-c.worker_count, c.id))
    packs: dict[int, tuple[int, ...]] = {0: ()}
    for idx, cell in enumerate(ordered):
        for total, members in tuple(packs.items()):
            if (combined := total + cell.worker_count) <= remaining:
                if (prev := packs.get(combined)) is None or len(members) + 1 < len(prev):
                    packs[combined] = (*members, idx)
    return (*own, *(ordered[i] for i in packs[max(packs)]))


def _is_provisioning(cell: rec.CellRecord) -> bool:
    p = cell.provider_phase
    return (
        cell.state is _CS.REGISTERING
        and p is not None
        and p is not CapacityStatus.REQUESTING
        and p in PENDING_CAPACITY_STATUSES
        and p not in QUEUED_CAPACITY_STATUSES
    )


def _capacity_summary(cells: tuple[rec.CellRecord, ...]) -> rec.WorkloadCapacitySummary:
    grouped: dict[tuple[rec.CellState, CapacityStatus | None], tuple[int, int]] = {}
    counts = dict.fromkeys(("ready", "requesting", "waiting", "provisioning", "lost"), (0, 0))
    for c in cells:
        wc = c.worker_count
        key = (c.state, c.provider_phase)
        pc, pw = grouped.get(key, (0, 0))
        grouped[key] = (pc + 1, pw + wc)
        for name, active in (
            ("ready", c.state is _CS.READY),
            ("requesting", c.provider_phase is CapacityStatus.REQUESTING),
            ("waiting", c.provider_phase in QUEUED_CAPACITY_STATUSES),
            ("provisioning", _is_provisioning(c)),
            ("lost", c.state is _CS.UNAVAILABLE or c.provider_phase is CapacityStatus.PROVIDER_ERROR),
        ):
            if active:
                bc, bw = counts[name]
                counts[name] = (bc + 1, bw + wc)
    phases = tuple(
        rec.WorkloadCapacityPhaseProgress(state=s, provider_phase=p, cells=cc, workers=wc)
        for (s, p), (cc, wc) in sorted(
            grouped.items(), key=lambda kv: (kv[0][0].value, "" if kv[0][1] is None else kv[0][1].value)
        )
    )
    return rec.WorkloadCapacitySummary(
        active_cells=len(cells),
        active_workers=sum(c.worker_count for c in cells),
        **{f"{k}_{unit}": counts[k][idx] for k in counts for idx, unit in enumerate(("cells", "workers"))},
        observed_tpu_vms=None
        if not cells or any(c.observed_tpu_vms is None for c in cells)
        else sum(c.observed_tpu_vms or 0 for c in cells),
        phases=phases,
    )


def _leading_pool_id(cells: tuple[rec.CellRecord, ...], first_choice: str | None) -> str | None:
    def rank(c: rec.CellRecord) -> int:
        if c.state is _CS.READY:
            return 4
        if _is_provisioning(c) or c.provider_phase in _ACTIVE_PHASES:
            return 3
        if c.provider_phase in QUEUED_CAPACITY_STATUSES:
            return 2
        return 1 if c.provider_phase is CapacityStatus.REQUESTING else 0

    ranked = [(rank(c), c.pool_id == first_choice, c.pool_id) for c in cells if c.pool_id]
    return first_choice if not ranked or max(ranked)[0] == 0 else max(ranked)[2]


def _capacity_retry(
    cells: tuple[rec.CellRecord, ...], commands: list[rec.OutboxRecord]
) -> rec.CapacityRetryProgress | None:
    gens = {c.id: c.generation for c in cells}
    relevant = [
        cmd
        for cmd in commands
        if cmd.topic == "capacity.apply"
        and cmd.aggregate_type == "cell"
        and gens.get(cmd.aggregate_id) == cmd.generation
    ]
    if not relevant:
        return None
    cmd = max(relevant, key=lambda c: (c.updated_at, c.created_at, c.id))
    return rec.CapacityRetryProgress(
        state=cmd.state,
        attempts=cmd.attempts,
        next_attempt_at=cmd.available_at if cmd.state is rec.OutboxState.FAILED else None,
        diagnostic=safe_provider_diagnostic(cmd.last_error),
        failure_code=cmd.failure_code,
    )


def _with_lost_cell_diagnostic(
    retry: rec.CapacityRetryProgress | None, cells: tuple[rec.CellRecord, ...]
) -> rec.CapacityRetryProgress | None:
    if retry is None or retry.diagnostic is not None:
        return retry
    lost = [
        c
        for c in cells
        if (c.state is _CS.UNAVAILABLE or c.provider_phase is CapacityStatus.PROVIDER_ERROR) and c.unavailable_detail
    ]
    if not lost:
        return retry
    newest = max(lost, key=lambda c: (c.updated_at, c.id))
    if (diag := safe_provider_diagnostic(newest.unavailable_detail)) is None:
        return retry
    return retry.model_copy(
        update={"diagnostic": diag, "failure_code": retry.failure_code or newest.provider_failure_code}
    )


def _phase(
    wl: rec.WorkloadRecord, cap: rec.WorkloadCapacitySummary, retry: rec.CapacityRetryProgress | None
) -> rec.WorkloadProgressPhase:
    denied = wl.autoscale_block_reason is _BR.QUEUE_ADMISSION_DENIED
    if wl.state in TERMINAL_WORKLOAD_STATES:
        return _WP.QUEUE_ADMISSION_DENIED if denied else _WP.TERMINAL
    if direct := _DIRECT_PHASE.get(wl.state):
        return direct
    ps = {e.provider_phase for e in cap.phases}
    active = bool(cap.waiting_workers or cap.provisioning_workers or cap.ready_workers or (ps & _ACTIVE_PHASES))
    for cond, phase in (
        (denied and not (cap.requesting_workers or active), _WP.QUEUE_ADMISSION_DENIED),
        (wl.preemption_id is not None, _WP.PREEMPTED),
        (wl.state is _WS.LEASED, _WP.WAITING_FOR_DISPATCH),
        (wl.autoscale_block_reason is _BR.SHARED_TPU_QUOTA, _WP.QUOTA_BLOCKED),
        (wl.autoscale_block_reason is _BR.CAPACITY_ACQUISITION_EXHAUSTED, _WP.PROVIDER_FAILURE),
        (wl.state is _WS.ADMITTED, _WP.WAITING_FOR_SCHEDULER),
        (cap.ready_workers >= wl.spec.cell_group_count * wl.spec.worker_count, _WP.READY_FOR_DISPATCH),
        (is_acquisition_backoff_reason(wl.scheduling_reason) and not active, _WP.PROVIDER_FAILURE),
        (bool(cap.requesting_workers), _WP.REQUESTING_CAPACITY),
        (CapacityStatus.EXECUTION_CONNECTING in ps, _WP.NATIVE_WORKERS_CONNECTING),
        (CapacityStatus.ACTIVE in ps, _WP.CAPACITY_ALLOCATED),
        (bool(cap.provisioning_workers), _WP.PROVISIONING),
        (bool(cap.waiting_workers), _WP.WAITING_FOR_CAPACITY),
        (CapacityStatus.HALTED_QUOTA in ps, _WP.QUOTA_BLOCKED),
        (
            retry is not None and retry.failure_code is CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED,
            _WP.QUEUE_ADMISSION_DENIED,
        ),
        (bool(cap.lost_workers or (retry is not None and retry.diagnostic is not None)), _WP.PROVIDER_FAILURE),
    ):
        if cond:
            return phase
    return _WP.WAITING_FOR_AUTOSCALER


__all__ = ("WorkloadProgressResolver",)
