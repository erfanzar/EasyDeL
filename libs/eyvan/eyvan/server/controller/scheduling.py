# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Committing what the pure scheduler decided."""

from __future__ import annotations

import secrets
import typing as tp
import uuid
from datetime import datetime, timedelta

from eyvan._internal.correlation import canonical_correlation_id
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, model_json
from eyvan.capacity.acquisition_backoff import is_acquisition_backoff_reason
from eyvan.domain import (
    InfeasibilityCode,
    PlacementDecision,
    PreemptionActionKind,
    PreemptionPlan,
    SchedulingResult,
)
from eyvan.domain.governance import requested_tpu_units, targeted_pool_ids
from eyvan.records import (
    AutoscaleBlockReason,
    CapacityPoolRecord,
    CellRecord,
    CellState,
    LeaseRecord,
    LeaseState,
    OutboxRecord,
    OutboxState,
    Principal,
    ResourceGang,
    Role,
    RoleGrant,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.controller._support import (
    _ACQUISITION_EXHAUSTED_SCHEDULING_REASON,
    _NON_DELETED_CELL_STATES,
    _NON_TERMINAL_WORKLOAD_STATES,
    _SHARED_TPU_QUOTA_SCHEDULING_REASON,
    _api_resources,
    _PreemptionVictim,
    load_missing_records,
    new_audit_event,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.control_plane import storage_scope
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES

_RECLAIMING_WORKLOAD_STATES = frozenset({WorkloadState.CHECKPOINTING, WorkloadState.CANCELLING})
_PREEMPTABLE_LEASE_STATES = frozenset({LeaseState.PENDING, LeaseState.ACTIVE, LeaseState.QUARANTINED})
_PREEMPTABLE_WORKLOAD_STATES = frozenset({WorkloadState.LEASED, WorkloadState.DISPATCHING, WorkloadState.RUNNING})
_AUTO_RECLAIM_INFEASIBILITY_CODES = frozenset(
    {
        InfeasibilityCode.NO_CELLS,
        InfeasibilityCode.INSUFFICIENT_CAPACITY,
        InfeasibilityCode.HARD_CONSTRAINT,
        InfeasibilityCode.PREEMPTION_UNSAFE,
    }
)


def _format_reclaim_reason(borrowers: list[str], deadline_at: datetime, now: datetime) -> str:
    remaining_s = max(1, round((deadline_at - now).total_seconds()))
    borrower_label = ", ".join(borrowers) or "borrowed job"
    return (
        f"Reclaiming borrowed capacity from {borrower_label} — "
        f"checkpoint deadline in {remaining_s}s ({deadline_at.isoformat()})"
    )


def _resolve_reclaim_scope(
    workload: WorkloadRecord,
    pools: list[CapacityPoolRecord],
) -> tuple[tuple[str, ...] | None, str | None, set[str]] | None:
    """Resolve compatible pool IDs, required accelerator, and allowed accelerator set.

    Returns ``None`` when non-empty ``allowed_accelerator_types`` matches no enabled pool.
    """

    pinned = targeted_pool_ids(workload.spec)
    if pinned:
        return pinned, None, set()
    if not (workload.spec.accelerator_type or workload.spec.allowed_accelerator_types):
        return None, None, set()
    allowed = (
        {workload.spec.accelerator_type.strip().lower()}
        if workload.spec.accelerator_type
        else {item.strip().lower() for item in workload.spec.allowed_accelerator_types if item.strip()}
    )
    matching = tuple(
        pool.id
        for pool in pools
        if pool.enabled
        and pool.accelerator_type is not None
        and pool.accelerator_type.strip().lower() in allowed
        and (workload.spec.region is None or pool.region == workload.spec.region)
    )
    if matching:
        return matching, None, allowed
    if workload.spec.accelerator_type:
        return None, workload.spec.accelerator_type, allowed
    return None


def _can_update_infeasibility(workload: WorkloadRecord | None, reason: str, now: datetime) -> bool:
    return (
        workload is not None
        and workload.state is WorkloadState.PENDING
        and not (workload.reclaim_deadline_at is not None and workload.reclaim_deadline_at > now)
        and workload.autoscale_block_reason is None
        and not is_acquisition_backoff_reason(workload.scheduling_reason)
        and workload.scheduling_reason != reason
    )


class _ControllerScheduling:
    """Committing what the pure scheduler decided."""

    def _build_lease_record(
        self,
        workload: WorkloadRecord,
        proposed: tp.Any,
        cell: CellRecord,
        *,
        group_id: str | None = None,
        group_index: int = 0,
        include_tpu_chips: bool = False,
    ) -> LeaseRecord:
        gang = workload.spec.gang
        return LeaseRecord(
            id=proposed.lease_id,
            workload_id=workload.id,
            cell_id=proposed.cell_id,
            cell_generation=cell.generation,
            org_id=workload.org_id,
            project_id=workload.project_id,
            resources=ResourceGang(
                replicas=gang.replicas,
                per_replica=gang.per_replica,
                required_topology=gang.required_topology,
            ),
            hourly_cost=float(proposed.hourly_cost),
            reserved_cost=float(proposed.reserved_cost),
            resource_hours_reserved=_api_resources(proposed.resource_hours_reserved),
            generation=workload.generation,
            fencing_token=secrets.token_urlsafe(32),
            tpu_chips=(proposed.tpu_chips or None) if include_tpu_chips else None,
            group_id=group_id,
            group_index=group_index,
            expires_at=utcnow() + timedelta(seconds=self.settings.lease_ttl_s),
        )

    async def _commit_placement(self, decision: PlacementDecision) -> None:
        if len(decision.all_leases) > 1:
            await self._commit_group_placement(decision)
            return
        async with self.repository.transaction() as transaction:
            workload = await transaction.get_workload(decision.workload_id)
            cell = await transaction.get_cell(decision.lease.cell_id)
        if not self._placement_ready(workload, [cell]):
            return
        assert workload is not None and cell is not None
        record = self._build_lease_record(workload, decision.lease, cell, include_tpu_chips=True)
        await self.service.create_lease(
            self._principal,
            record,
            idempotency_key=f"schedule:{record.id}:{record.generation}",
        )
        if workload.reclaim_deadline_at is not None or workload.reclaim_requested_by is not None:
            await self._clear_waiting_reclaim_markers(workload.id)

    async def _commit_group_placement(self, decision: PlacementDecision) -> None:
        """Persist every member of a spread-cell pod placement atomically."""

        async with self.repository.transaction() as transaction:
            workload = await transaction.get_workload(decision.workload_id)
            cells = {lease.cell_id: await transaction.get_cell(lease.cell_id) for lease in decision.all_leases}
        if len(cells) != len(decision.all_leases) or not self._placement_ready(workload, list(cells.values())):
            return
        assert workload is not None
        group_id = stable_id("pod_group", workload.id, workload.attempt, workload.generation)
        records = tuple(
            self._build_lease_record(workload, proposed, cells[proposed.cell_id], group_id=group_id, group_index=idx)
            for idx, proposed in enumerate(decision.all_leases)
            if cells[proposed.cell_id] is not None
        )
        await self.service.create_lease_group(
            self._principal,
            records,
            idempotency_key=f"schedule-group:{group_id}",
        )
        if workload.reclaim_deadline_at is not None or workload.reclaim_requested_by is not None:
            await self._clear_waiting_reclaim_markers(workload.id)

    @staticmethod
    def _placement_ready(workload: WorkloadRecord | None, cells: list[CellRecord | None]) -> bool:
        return (
            workload is not None
            and workload.state is WorkloadState.PENDING
            and workload.preemption_id is None
            and all(
                cell is not None
                and cell.state is CellState.READY
                and cell.autoscale_request_workload_id in {None, workload.id}
                for cell in cells
            )
        )

    async def _clear_waiting_reclaim_markers(self, workload_id: str) -> None:
        async with self.repository.transaction() as transaction:
            current = await transaction.get_workload(workload_id)
            if current is None or (current.reclaim_deadline_at is None and current.reclaim_requested_by is None):
                return
            await transaction.put_workload(
                current.model_copy(
                    update={"reclaim_deadline_at": None, "reclaim_requested_by": None, "updated_at": utcnow()}
                )
            )

    async def _revalidate_preemption_plan(
        self,
        transaction: RepositorySession,
        target: WorkloadRecord,
        active_leases: list[LeaseRecord],
        *,
        cell_id: str,
        victim_lease_ids: tuple[str, ...],
    ) -> PreemptionPlan | None:
        assert self.service.scheduler is not None
        budget = await transaction.get_budget(target.org_id, target.project_id)
        active_wids = {active.workload_id for active in active_leases}
        validation_map = {
            w.id: w
            for w in await transaction.list_workloads(states=_NON_TERMINAL_WORKLOAD_STATES)
            if w.id == target.id or w.id in active_wids
        }
        await load_missing_records(validation_map, active_wids, transaction.get_workload)
        refreshed = self.service.scheduler.schedule(
            list(validation_map.values()),
            await transaction.list_cells(states=_NON_DELETED_CELL_STATES),
            leases=active_leases,
            budgets=() if budget is None else (budget,),
            quotas=await transaction.list_quotas(org_id=target.org_id),
            policies=await transaction.list_policies(),
            grants=await transaction.list_budget_grants() if self.service.plane_id else [],
            quota_grants=await transaction.list_quota_grants() if self.service.plane_id else [],
            plane_id=self.service.plane_id,
        )
        current_plan = next((c for c in refreshed.preemptions if c.workload_id == target.id), None)
        if (
            current_plan is None
            or current_plan.cell_id != cell_id
            or tuple(v.lease_id for v in current_plan.victims) != victim_lease_ids
        ):
            return None
        return current_plan

    @staticmethod
    async def _lock_admission_scopes(
        transaction: RepositorySession,
        target: WorkloadRecord,
        victims: list[tuple[LeaseRecord, WorkloadRecord]],
    ) -> None:
        scopes = [(target.org_id, target.project_id)]
        scopes.extend(
            scope
            for scope in sorted({(w.org_id, w.project_id) for _, w in victims})
            if scope != (target.org_id, target.project_id)
        )
        for org_id, project_id in scopes:
            await transaction.get_idempotency("fleet", "admission.org", storage_scope(org_id, ""))
            await transaction.get_idempotency("fleet", "admission.project", storage_scope(org_id, project_id))

    async def _commit_preemption(self, plan: PreemptionPlan) -> None:
        now = utcnow()
        async with self.repository.transaction() as transaction:
            target = await transaction.get_workload(plan.workload_id)
            if target is None or target.state is not WorkloadState.PENDING or self.service.scheduler is None:
                return
            if target.preemption_id is not None:
                existing = await transaction.get_outbox(target.preemption_id)
                if existing is not None and existing.state is not OutboxState.SUCCEEDED:
                    return
            active_leases = await transaction.list_leases(states=ACTIVE_LEASE_STATES)
            lease_snapshots = {lease.id: lease for lease in active_leases}
            victims: list[tuple[LeaseRecord, WorkloadRecord]] = []
            for proposed in plan.victims:
                snapshot = lease_snapshots.get(proposed.lease_id)
                if snapshot is None:
                    return
                workload = await transaction.get_workload(snapshot.workload_id)
                lease = await transaction.get_lease(snapshot.id)
                if workload is None or lease is None:
                    return
                victims.append((lease, workload))

            await self._lock_admission_scopes(transaction, target, victims)
            cell = await transaction.get_cell(plan.cell_id)
            if cell is None or cell.state is not CellState.READY:
                return
            policy = await transaction.get_policy(target.org_id, target.project_id)
            if policy is not None:
                try:
                    self.service._validate_workload_policy(target.spec, policy)
                except InputError:
                    return
            current_plan = await self._revalidate_preemption_plan(
                transaction,
                target,
                active_leases,
                cell_id=plan.cell_id,
                victim_lease_ids=tuple(v.lease_id for v in plan.victims),
            )
            if current_plan is None:
                return
            plan = current_plan

            by_lease = {lease.id: (lease, workload) for lease, workload in victims}
            for proposed in plan.victims:
                lease, workload = by_lease[proposed.lease_id]
                # Membership (not leader equality) so multi-cell gangs can be preempted atomically.
                held = set(workload.lease_ids) or ({workload.lease_id} if workload.lease_id else set())
                if (
                    lease.state not in _PREEMPTABLE_LEASE_STATES
                    or lease.id not in held
                    or workload.generation != lease.generation
                    or workload.state not in _PREEMPTABLE_WORKLOAD_STATES
                ):
                    return

            command_id = stable_id("cmd_preempt_plan", target.id, target.attempt, target.generation, uuid.uuid4().hex)
            target = target.model_copy(
                update={
                    "scheduling_reason": "waiting for checkpoint-aware preemption",
                    "preemption_id": command_id,
                    "updated_at": now,
                }
            )
            await transaction.put_workload(target)
            victim_payloads: list[JsonObject] = []
            for victim in plan.victims:
                lease, workload = by_lease[victim.lease_id]
                prev_lease_state, prev_workload_state = lease.state, workload.state
                lease = lease.model_copy(
                    update={"state": LeaseState.REVOKING, "revocation_reason": "preemption", "updated_at": now}
                )
                should_checkpoint = (
                    victim.action is PreemptionActionKind.CHECKPOINT_AND_STOP and workload.remote_id is not None
                )
                next_state = WorkloadState.CHECKPOINTING if should_checkpoint else WorkloadState.CANCELLING
                workload = workload.model_copy(
                    update={"state": next_state, "preemption_id": command_id, "updated_at": now}
                )
                await transaction.put_lease(lease)
                await transaction.put_workload(workload)
                victim_payloads.append(
                    model_json(
                        _PreemptionVictim(
                            workload_id=workload.id,
                            lease_id=lease.id,
                            cell_id=lease.cell_id,
                            generation=workload.generation,
                            checkpoint=should_checkpoint,
                            grace_period_seconds=victim.grace_period_seconds,
                            hook=workload.spec.checkpoint_hook if should_checkpoint else None,
                            output_uri=workload.spec.checkpoint_output_uri if should_checkpoint else None,
                            workload_state=prev_workload_state,
                            lease_state=prev_lease_state,
                        )
                    )
                )
                await transaction.append_event(
                    new_audit_event(
                        actor=self._principal.subject,
                        org_id=workload.org_id,
                        project_id=workload.project_id,
                        entity_type="workload",
                        entity_id=workload.id,
                        action="workload.preemption_started",
                        new_state=next_state.value,
                        payload={"target_workload_id": target.id, "lease_id": lease.id},
                    )
                )
            await transaction.put_outbox(
                OutboxRecord(
                    id=command_id,
                    topic="workload.preempt",
                    correlation_id=canonical_correlation_id(target.id) if self.service.correlation_enabled else None,
                    aggregate_type="workload",
                    aggregate_id=target.id,
                    idempotency_key=command_id,
                    generation=target.generation,
                    payload={
                        "target_workload_id": target.id,
                        "target_generation": target.generation,
                        "target_attempt": target.attempt,
                        "cell_id": plan.cell_id,
                        "execution_started": False,
                        "victims": victim_payloads,
                    },
                )
            )

    @staticmethod
    async def _matching_inflight_reclaims(
        transaction: RepositorySession,
        owner_id: str,
        now: datetime,
        compatible_pool_ids: tuple[str, ...] | None,
        required_accel: str | None,
        allowed_accels: set[str],
    ) -> list[WorkloadRecord]:
        raw = [
            c
            for c in await transaction.list_workloads(states=_RECLAIMING_WORKLOAD_STATES)
            if c.reclaim_requested_by == owner_id and c.reclaim_deadline_at is not None and c.reclaim_deadline_at > now
        ]
        if not raw:
            return []
        leases_by_id = {lease.id: lease for lease in await transaction.list_leases(states=ACTIVE_LEASE_STATES)}
        cells_by_id = {cell.id: cell for cell in await transaction.list_cells(states=_NON_DELETED_CELL_STATES)}
        compat_set = set(compatible_pool_ids) if compatible_pool_ids is not None else None
        req_norm = required_accel.strip().lower() if required_accel else None
        matched: list[WorkloadRecord] = []
        for candidate in raw:
            lids = candidate.lease_ids or ((candidate.lease_id,) if candidate.lease_id is not None else ())
            cand_pools: set[str] = set()
            cand_accels: set[str] = set()
            for lid in lids:
                lease = leases_by_id.get(lid)
                cell = cells_by_id.get(lease.cell_id) if lease is not None else None
                if cell is None:
                    continue
                if cell.pool_id:
                    cand_pools.add(cell.pool_id)
                if cell.accelerator_type:
                    cand_accels.add(cell.accelerator_type.strip().lower())
            if not cand_pools:
                cand_pools.update(targeted_pool_ids(candidate.spec))
            if not cand_accels and candidate.spec.accelerator_type:
                cand_accels.add(candidate.spec.accelerator_type.strip().lower())
            if compat_set is not None:
                ok = bool(cand_pools & compat_set)
            elif req_norm is not None:
                ok = req_norm in cand_accels
            elif allowed_accels:
                ok = bool(cand_accels & allowed_accels)
            else:
                ok = True
            if ok:
                matched.append(candidate)
        return matched

    async def _auto_reclaim_for_infeasible_owners(self, result: SchedulingResult) -> set[str]:
        """Automatically trigger graceful reclaim for guaranteed owners blocked by borrowers."""

        if not getattr(self.service, "governance_enabled", False):
            return set()
        reclaimed_waiting: set[str] = set()
        now = utcnow()
        for failure in result.infeasibilities:
            if failure.code not in _AUTO_RECLAIM_INFEASIBILITY_CODES:
                continue
            async with self.repository.transaction() as transaction:
                workload = await transaction.get_workload(failure.workload_id)
                if (
                    workload is None
                    or workload.state is not WorkloadState.PENDING
                    or not workload.schedulable
                    or workload.coordination_kind is not None
                    or workload.preemption_id is not None
                ):
                    continue
                if workload.reclaim_deadline_at is not None and workload.reclaim_deadline_at > now:
                    reclaimed_waiting.add(workload.id)
                    continue
                needed_tpu = requested_tpu_units(workload.spec)
                if needed_tpu <= 0:
                    continue
                owner = await transaction.get_user(workload.created_by)
                if (
                    owner is None
                    or owner.disabled
                    or not (owner.guaranteed_tpu_units and owner.guaranteed_tpu_units > 0)
                ):
                    continue
                scope = _resolve_reclaim_scope(workload, await transaction.list_capacity_pools())
                if scope is None:
                    continue
                compatible_pool_ids, required_accel, allowed_accels = scope
                active_for_owner = await self._matching_inflight_reclaims(
                    transaction, workload.created_by, now, compatible_pool_ids, required_accel, allowed_accels
                )
                if active_for_owner:
                    deadline_at = max(
                        c.reclaim_deadline_at for c in active_for_owner if c.reclaim_deadline_at is not None
                    )
                    borrowers = sorted({c.created_by for c in active_for_owner})
                    await transaction.put_workload(
                        workload.model_copy(
                            update={
                                "scheduling_reason": _format_reclaim_reason(borrowers, deadline_at, now),
                                "reclaim_deadline_at": deadline_at,
                                "reclaim_requested_by": workload.created_by,
                                "updated_at": now,
                            }
                        )
                    )
                    reclaimed_waiting.add(workload.id)
                    continue

            plan = await self.service.plan_reclaim_for(
                Principal(subject=workload.created_by),
                tpu_units=needed_tpu,
                compatible_pool_ids=compatible_pool_ids,
                required_accelerator_type=required_accel,
            )
            if not plan.allowed or not plan.victims:
                continue
            async with self.repository.transaction() as tx:
                victims = [await tx.get_workload(vid) for vid in plan.victims]
            if any(v is None or v.state is not WorkloadState.RUNNING for v in victims):
                continue

            actor = Principal(subject=f"reclaim:{workload.created_by}", grants=(RoleGrant(role=Role.FLEET_ADMIN),))
            default_grace = self.settings.default_reclaim_grace_s if self.settings.default_reclaim_grace_s >= 0 else 600
            reclaimed_victims: list[WorkloadRecord] = []
            for victim in victims:
                assert victim is not None
                grace = (
                    victim.spec.checkpoint_grace_seconds if victim.spec.checkpoint_grace_seconds > 0 else default_grace
                )
                try:
                    updated, _ = await self.service.reclaim_workload(
                        actor,
                        victim.id,
                        idempotency_key=(
                            f"auto-reclaim:{workload.id}:{workload.generation}:{victim.id}:{victim.generation}"
                        ),
                        reason=f"reclaiming borrowed capacity for {workload.created_by} (workload {workload.id})"[:500],
                        grace_seconds=grace,
                        requested_by=workload.created_by,
                    )
                except ConflictError:
                    continue
                reclaimed_victims.append(updated)
            if not reclaimed_victims:
                continue
            deadlines = [v.reclaim_deadline_at for v in reclaimed_victims if v.reclaim_deadline_at is not None]
            now_after = utcnow()
            deadline_at = (
                max(deadlines) if deadlines else now_after + timedelta(seconds=self.settings.default_reclaim_grace_s)
            )
            reason_text = _format_reclaim_reason(
                sorted({v.created_by for v in reclaimed_victims}), deadline_at, now_after
            )
            async with self.repository.transaction() as transaction:
                current_owner = await transaction.get_workload(workload.id)
                if current_owner is not None and current_owner.state is WorkloadState.PENDING:
                    await transaction.put_workload(
                        current_owner.model_copy(
                            update={
                                "scheduling_reason": reason_text,
                                "reclaim_deadline_at": deadline_at,
                                "reclaim_requested_by": current_owner.created_by,
                                "updated_at": utcnow(),
                            }
                        )
                    )
            reclaimed_waiting.add(workload.id)
        return reclaimed_waiting

    async def _record_infeasibilities(self, result: SchedulingResult) -> None:
        if not result.infeasibilities:
            return
        reclaimed_waiting = await self._auto_reclaim_for_infeasible_owners(result)
        now = utcnow()
        reason_by_id = {
            failure.workload_id: f"{failure.code.value}: {failure.message}"
            for failure in result.infeasibilities
            if failure.workload_id not in reclaimed_waiting
        }
        if not reason_by_id:
            return
        pending_by_id = {w.id: w for w in await self._cached_pending_workloads()}
        candidates = [
            wid for wid, reason in reason_by_id.items() if _can_update_infeasibility(pending_by_id.get(wid), reason, now)
        ]
        if not candidates:
            return
        async with self.repository.transaction() as transaction:
            registering_owners = {
                cell.autoscale_request_workload_id
                for cell in await transaction.list_cells(state=CellState.REGISTERING)
                if cell.autoscale_request_workload_id is not None
            }
            for wid in candidates:
                workload = await transaction.get_workload(wid)
                reason = reason_by_id[wid]
                if not _can_update_infeasibility(workload, reason, now) or workload.id in registering_owners:
                    continue
                assert workload is not None
                await transaction.put_workload(
                    workload.model_copy(update={"scheduling_reason": reason, "updated_at": utcnow()})
                )

    @staticmethod
    async def _has_active_autoscale_capacity(
        transaction: RepositorySession,
        workload: WorkloadRecord,
    ) -> bool:
        """Return whether an owned physical cell is still being provisioned."""

        return any(
            cell.state is CellState.REGISTERING
            for cell in await transaction.list_cells_for_autoscale_request(workload.id)
        )

    async def _sync_autoscale_block(
        self,
        workloads: tuple[WorkloadRecord, ...],
        blocked_ids: frozenset[str],
        *,
        block_reason: AutoscaleBlockReason,
        scheduling_reason: str,
        clear_admission_denial: bool = False,
        check_reason_on_set: bool = False,
    ) -> None:
        pending = tuple(sorted({w.id for w in workloads if w.state is WorkloadState.PENDING}))
        if not pending:
            return
        async with self.repository.transaction() as transaction:
            for wid in pending:
                workload = await transaction.get_workload(wid)
                if workload is None or workload.state is not WorkloadState.PENDING:
                    continue
                blocked = workload.id in blocked_ids
                already = workload.autoscale_block_reason is block_reason
                if blocked:
                    if already and (not check_reason_on_set or workload.scheduling_reason == scheduling_reason):
                        continue
                    update: dict[str, object] = {
                        "autoscale_block_reason": block_reason,
                        "scheduling_reason": scheduling_reason,
                        "updated_at": utcnow(),
                    }
                    if clear_admission_denial:
                        update["queue_admission_denial"] = None
                    await transaction.put_workload(workload.model_copy(update=update))
                elif already:
                    update = {
                        "autoscale_block_reason": None,
                        "scheduling_reason": (
                            None if workload.scheduling_reason == scheduling_reason else workload.scheduling_reason
                        ),
                        "updated_at": utcnow(),
                    }
                    if clear_admission_denial:
                        update["queue_admission_denial"] = None
                    await transaction.put_workload(workload.model_copy(update=update))

    async def _record_acquisition_exhausted(
        self,
        workloads: tuple[WorkloadRecord, ...],
        exhausted_workload_ids: frozenset[str],
    ) -> None:
        """Persist or clear the capacity-acquisition-exhausted marker for pending workloads."""

        await self._sync_autoscale_block(
            workloads,
            exhausted_workload_ids,
            block_reason=AutoscaleBlockReason.CAPACITY_ACQUISITION_EXHAUSTED,
            scheduling_reason=_ACQUISITION_EXHAUSTED_SCHEDULING_REASON,
        )

    async def _record_autoscale_quota_blocks(
        self,
        workloads: tuple[WorkloadRecord, ...],
        blocked_workload_ids: frozenset[str],
    ) -> None:
        """Persist or clear the shared-Spot-quota block marker for pending workloads."""

        await self._sync_autoscale_block(
            workloads,
            blocked_workload_ids,
            block_reason=AutoscaleBlockReason.SHARED_TPU_QUOTA,
            scheduling_reason=_SHARED_TPU_QUOTA_SCHEDULING_REASON,
            clear_admission_denial=True,
            check_reason_on_set=True,
        )
