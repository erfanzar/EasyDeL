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

from eyvan import domain as _dom
from eyvan import records as rec
from eyvan._internal.correlation import canonical_correlation_id
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, model_json
from eyvan.capacity.acquisition_backoff import is_acquisition_backoff_reason
from eyvan.domain.governance import requested_tpu_units, targeted_pool_ids
from eyvan.server.controller import _support as _sup
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES

_WS = rec.WorkloadState
_LS = rec.LeaseState
_CS = rec.CellState
_BR = rec.AutoscaleBlockReason
_PREEMPTABLE_LEASE_STATES = frozenset({_LS.PENDING, _LS.ACTIVE, _LS.QUARANTINED})
_PREEMPTABLE_WORKLOAD_STATES = frozenset({_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING})
_AUTO_RECLAIM_CODES = frozenset(
    {
        _dom.InfeasibilityCode.NO_CELLS,
        _dom.InfeasibilityCode.INSUFFICIENT_CAPACITY,
        _dom.InfeasibilityCode.HARD_CONSTRAINT,
        _dom.InfeasibilityCode.PREEMPTION_UNSAFE,
    }
)


def _format_reclaim_reason(borrowers: list[str], deadline_at: datetime, now: datetime) -> str:
    rem = max(1, round((deadline_at - now).total_seconds()))
    who = ", ".join(borrowers) or "borrowed job"
    return f"Reclaiming borrowed capacity from {who} — checkpoint deadline in {rem}s ({deadline_at.isoformat()})"


def _resolve_reclaim_scope(
    wl: rec.WorkloadRecord, pools: list[rec.CapacityPoolRecord]
) -> tuple[tuple[str, ...] | None, str | None, set[str]] | None:
    if pinned := targeted_pool_ids(wl.spec):
        return pinned, None, set()
    if not (wl.spec.accelerator_type or wl.spec.allowed_accelerator_types):
        return None, None, set()
    allowed = (
        {wl.spec.accelerator_type.strip().lower()}
        if wl.spec.accelerator_type
        else {item.strip().lower() for item in wl.spec.allowed_accelerator_types if item.strip()}
    )
    matching = tuple(
        p.id
        for p in pools
        if p.enabled
        and p.accelerator_type is not None
        and p.accelerator_type.strip().lower() in allowed
        and (wl.spec.region is None or p.region == wl.spec.region)
    )
    if matching:
        return matching, None, allowed
    return (None, wl.spec.accelerator_type, allowed) if wl.spec.accelerator_type else None


def _can_update_infeasibility(wl: rec.WorkloadRecord | None, reason: str, now: datetime) -> bool:
    return (
        wl is not None
        and wl.state is _WS.PENDING
        and not (wl.reclaim_deadline_at is not None and wl.reclaim_deadline_at > now)
        and wl.autoscale_block_reason is None
        and not is_acquisition_backoff_reason(wl.scheduling_reason)
        and wl.scheduling_reason != reason
    )


class _ControllerScheduling:
    """Committing what the pure scheduler decided."""

    def _build_lease_record(
        self,
        wl: rec.WorkloadRecord,
        proposed: tp.Any,
        cell: rec.CellRecord,
        *,
        group_id: str | None = None,
        group_index: int = 0,
        include_tpu_chips: bool = False,
    ) -> rec.LeaseRecord:
        g = wl.spec.gang
        return rec.LeaseRecord(
            id=proposed.lease_id,
            workload_id=wl.id,
            cell_id=proposed.cell_id,
            cell_generation=cell.generation,
            org_id=wl.org_id,
            project_id=wl.project_id,
            resources=rec.ResourceGang(
                replicas=g.replicas, per_replica=g.per_replica, required_topology=g.required_topology
            ),
            hourly_cost=float(proposed.hourly_cost),
            reserved_cost=float(proposed.reserved_cost),
            resource_hours_reserved=_sup._api_resources(proposed.resource_hours_reserved),
            generation=wl.generation,
            fencing_token=secrets.token_urlsafe(32),
            tpu_chips=(proposed.tpu_chips or None) if include_tpu_chips else None,
            group_id=group_id,
            group_index=group_index,
            expires_at=rec.utcnow() + timedelta(seconds=self.settings.lease_ttl_s),
        )

    async def _commit_placement(self, decision: _dom.PlacementDecision) -> None:
        is_group = len(decision.all_leases) > 1
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(decision.workload_id)
            cells = {ls.cell_id: await tx.get_cell(ls.cell_id) for ls in decision.all_leases}
        if len(cells) != len(decision.all_leases) or not self._placement_ready(wl, list(cells.values())):
            return
        assert wl is not None
        if is_group:
            gid = stable_id("pod_group", wl.id, wl.attempt, wl.generation)
            records = tuple(
                self._build_lease_record(wl, prop, cells[prop.cell_id], group_id=gid, group_index=idx)
                for idx, prop in enumerate(decision.all_leases)
                if cells[prop.cell_id] is not None
            )
            await self.service.create_lease_group(self._principal, records, idempotency_key=f"schedule-group:{gid}")
        else:
            cell = cells[decision.lease.cell_id]
            assert cell is not None
            record = self._build_lease_record(wl, decision.lease, cell, include_tpu_chips=True)
            await self.service.create_lease(
                self._principal, record, idempotency_key=f"schedule:{record.id}:{record.generation}"
            )
        if wl.reclaim_deadline_at is not None or wl.reclaim_requested_by is not None:
            await self._clear_reclaim_markers(wl.id)

    @staticmethod
    def _placement_ready(wl: rec.WorkloadRecord | None, cells: list[rec.CellRecord | None]) -> bool:
        return (
            wl is not None
            and wl.state is _WS.PENDING
            and wl.preemption_id is None
            and all(
                c is not None and c.state is _CS.READY and c.autoscale_request_workload_id in {None, wl.id}
                for c in cells
            )
        )

    async def _revalidate_preemption_plan(
        self,
        tx: RepositorySession,
        target: rec.WorkloadRecord,
        active_leases: list[rec.LeaseRecord],
        *,
        cell_id: str,
        victim_lease_ids: tuple[str, ...],
    ) -> _dom.PreemptionPlan | None:
        assert self.service.scheduler is not None
        budget = await tx.get_budget(target.org_id, target.project_id)
        active_wids = {a.workload_id for a in active_leases}
        vmap = {
            w.id: w
            for w in await tx.list_workloads(states=_sup._NON_TERMINAL_WORKLOAD_STATES)
            if w.id == target.id or w.id in active_wids
        }
        await _sup.load_missing_records(vmap, active_wids, tx.get_workload)
        refreshed = self.service.scheduler.schedule(
            list(vmap.values()),
            await tx.list_cells(states=_sup._NON_DELETED_CELL_STATES),
            leases=active_leases,
            budgets=() if budget is None else (budget,),
            quotas=await tx.list_quotas(org_id=target.org_id),
            policies=await tx.list_policies(),
            grants=await tx.list_budget_grants() if self.service.plane_id else [],
            quota_grants=await tx.list_quota_grants() if self.service.plane_id else [],
            plane_id=self.service.plane_id,
        )
        cur = next((c for c in refreshed.preemptions if c.workload_id == target.id), None)
        if cur is None or cur.cell_id != cell_id or tuple(v.lease_id for v in cur.victims) != victim_lease_ids:
            return None
        return cur

    async def _commit_preemption(self, plan: _dom.PreemptionPlan) -> None:
        now = rec.utcnow()
        async with self.repository.transaction() as tx:
            target = await tx.get_workload(plan.workload_id)
            if target is None or target.state is not _WS.PENDING or self.service.scheduler is None:
                return
            if target.preemption_id is not None:
                ex = await tx.get_outbox(target.preemption_id)
                if ex is not None and ex.state is not rec.OutboxState.SUCCEEDED:
                    return
            active_leases = await tx.list_leases(states=ACTIVE_LEASE_STATES)
            snaps = {ls.id: ls for ls in active_leases}
            victims: list[tuple[rec.LeaseRecord, rec.WorkloadRecord]] = []
            for prop in plan.victims:
                if (snap := snaps.get(prop.lease_id)) is None:
                    return
                wl = await tx.get_workload(snap.workload_id)
                ls = await tx.get_lease(snap.id)
                if wl is None or ls is None:
                    return
                victims.append((ls, wl))

            await self.service._lock_admission_scope(tx, target.org_id, target.project_id)
            for org_id, project_id in sorted(
                {(w.org_id, w.project_id) for _, w in victims} - {(target.org_id, target.project_id)}
            ):
                await self.service._lock_admission_scope(tx, org_id, project_id)
            cell = await tx.get_cell(plan.cell_id)
            if cell is None or cell.state is not _CS.READY:
                return
            if (policy := await tx.get_policy(target.org_id, target.project_id)) is not None:
                try:
                    self.service._validate_workload_policy(target.spec, policy)
                except InputError:
                    return
            cur_plan = await self._revalidate_preemption_plan(
                tx, target, active_leases, cell_id=plan.cell_id, victim_lease_ids=tuple(v.lease_id for v in plan.victims)
            )
            if cur_plan is None:
                return
            plan = cur_plan
            by_lease = {ls.id: (ls, wl) for ls, wl in victims}
            for prop in plan.victims:
                ls, wl = by_lease[prop.lease_id]
                if (
                    ls.state not in _PREEMPTABLE_LEASE_STATES
                    or ls.id not in self._workload_lease_ids(wl)
                    or wl.generation != ls.generation
                    or wl.state not in _PREEMPTABLE_WORKLOAD_STATES
                ):
                    return

            cmd_id = stable_id("cmd_preempt_plan", target.id, target.attempt, target.generation, uuid.uuid4().hex)
            target = target.model_copy(
                update={
                    "scheduling_reason": "waiting for checkpoint-aware preemption",
                    "preemption_id": cmd_id,
                    "updated_at": now,
                }
            )
            await tx.put_workload(target)
            victim_payloads: list[JsonObject] = []
            for v in plan.victims:
                ls, wl = by_lease[v.lease_id]
                prev_ls = ls.state
                prev_ws = wl.state
                ls = ls.model_copy(update={"state": _LS.REVOKING, "revocation_reason": "preemption", "updated_at": now})
                ckpt = v.action is _dom.PreemptionActionKind.CHECKPOINT_AND_STOP and wl.remote_id is not None
                nxt = _WS.CHECKPOINTING if ckpt else _WS.CANCELLING
                wl = wl.model_copy(update={"state": nxt, "preemption_id": cmd_id, "updated_at": now})
                await tx.put_lease(ls)
                await tx.put_workload(wl)
                victim_payloads.append(
                    model_json(
                        _sup._PreemptionVictim(
                            workload_id=wl.id,
                            lease_id=ls.id,
                            cell_id=ls.cell_id,
                            generation=wl.generation,
                            checkpoint=ckpt,
                            grace_period_seconds=v.grace_period_seconds,
                            hook=wl.spec.checkpoint_hook if ckpt else None,
                            output_uri=wl.spec.checkpoint_output_uri if ckpt else None,
                            workload_state=prev_ws,
                            lease_state=prev_ls,
                        )
                    )
                )
                await self._audit(
                    tx,
                    "workload",
                    wl.id,
                    "workload.preemption_started",
                    org_id=wl.org_id,
                    project_id=wl.project_id,
                    new_state=nxt.value,
                    payload={"target_workload_id": target.id, "lease_id": ls.id},
                )
            await tx.put_outbox(
                rec.OutboxRecord(
                    id=cmd_id,
                    topic="workload.preempt",
                    correlation_id=canonical_correlation_id(target.id) if self.service.correlation_enabled else None,
                    aggregate_type="workload",
                    aggregate_id=target.id,
                    idempotency_key=cmd_id,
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
        tx: RepositorySession,
        owner_id: str,
        now: datetime,
        compat_pools: tuple[str, ...] | None,
        req_accel: str | None,
        allowed_accels: set[str],
    ) -> list[rec.WorkloadRecord]:
        raw = [
            c
            for c in await tx.list_workloads(states=_sup._PREEMPT_WL_STATES)
            if c.reclaim_requested_by == owner_id and c.reclaim_deadline_at is not None and c.reclaim_deadline_at > now
        ]
        if not raw:
            return []
        leases = {ls.id: ls for ls in await tx.list_leases(states=ACTIVE_LEASE_STATES)}
        cells = {c.id: c for c in await tx.list_cells(states=_sup._NON_DELETED_CELL_STATES)}
        compat_set = set(compat_pools) if compat_pools is not None else None
        req_norm = req_accel.strip().lower() if req_accel else None
        matched: list[rec.WorkloadRecord] = []
        for cand in raw:
            lids = cand.lease_ids or ((cand.lease_id,) if cand.lease_id is not None else ())
            c_cells = [cells[ls.cell_id] for lid in lids if (ls := leases.get(lid)) and ls.cell_id in cells]
            c_pools = {c.pool_id for c in c_cells if c.pool_id} or set(targeted_pool_ids(cand.spec))
            c_accels = {c.accelerator_type.strip().lower() for c in c_cells if c.accelerator_type}
            if not c_accels and cand.spec.accelerator_type:
                c_accels.add(cand.spec.accelerator_type.strip().lower())
            if (
                bool(c_pools & compat_set)
                if compat_set is not None
                else (
                    req_norm in c_accels
                    if req_norm is not None
                    else (bool(c_accels & allowed_accels) if allowed_accels else True)
                )
            ):
                matched.append(cand)
        return matched

    @staticmethod
    async def _mark_reclaim_waiting(
        tx: RepositorySession, wl: rec.WorkloadRecord, borrowers: list[str], deadline_at: datetime, now: datetime
    ) -> None:
        await tx.put_workload(
            wl.model_copy(
                update={
                    "scheduling_reason": _format_reclaim_reason(borrowers, deadline_at, now),
                    "reclaim_deadline_at": deadline_at,
                    "reclaim_requested_by": wl.created_by,
                    "updated_at": now,
                }
            )
        )

    async def _auto_reclaim_for_infeasible_owners(self, result: _dom.SchedulingResult) -> set[str]:
        if not getattr(self.service, "governance_enabled", False):
            return set()
        reclaimed_waiting: set[str] = set()
        now = rec.utcnow()
        for failure in result.infeasibilities:
            if failure.code not in _AUTO_RECLAIM_CODES:
                continue
            async with self.repository.transaction() as tx:
                wl = await tx.get_workload(failure.workload_id)
                if (
                    wl is None
                    or wl.state is not _WS.PENDING
                    or not wl.schedulable
                    or wl.coordination_kind is not None
                    or wl.preemption_id is not None
                ):
                    continue
                if wl.reclaim_deadline_at is not None and wl.reclaim_deadline_at > now:
                    reclaimed_waiting.add(wl.id)
                    continue
                if (needed_tpu := requested_tpu_units(wl.spec)) <= 0:
                    continue
                owner = await tx.get_user(wl.created_by)
                if (
                    owner is None
                    or owner.disabled
                    or not (owner.guaranteed_tpu_units and owner.guaranteed_tpu_units > 0)
                ):
                    continue
                if (scope := _resolve_reclaim_scope(wl, await tx.list_capacity_pools())) is None:
                    continue
                compat_pools, req_accel, allowed_accels = scope
                if active := await self._matching_inflight_reclaims(
                    tx, wl.created_by, now, compat_pools, req_accel, allowed_accels
                ):
                    deadline_at = max(c.reclaim_deadline_at for c in active if c.reclaim_deadline_at is not None)
                    await self._mark_reclaim_waiting(tx, wl, sorted({c.created_by for c in active}), deadline_at, now)
                    reclaimed_waiting.add(wl.id)
                    continue

            plan = await self.service.plan_reclaim_for(
                rec.Principal(subject=wl.created_by),
                tpu_units=needed_tpu,
                compatible_pool_ids=compat_pools,
                required_accelerator_type=req_accel,
            )
            if not plan.allowed or not plan.victims:
                continue
            async with self.repository.transaction() as tx:
                victims = [await tx.get_workload(vid) for vid in plan.victims]
            if any(v is None or v.state is not _WS.RUNNING for v in victims):
                continue

            actor = rec.Principal(subject=f"reclaim:{wl.created_by}", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
            default_grace = self.settings.default_reclaim_grace_s if self.settings.default_reclaim_grace_s >= 0 else 600
            reclaimed_victims: list[rec.WorkloadRecord] = []
            for victim in victims:
                assert victim is not None
                grace = (
                    victim.spec.checkpoint_grace_seconds if victim.spec.checkpoint_grace_seconds > 0 else default_grace
                )
                try:
                    updated, _ = await self.service.reclaim_workload(
                        actor,
                        victim.id,
                        idempotency_key=f"auto-reclaim:{wl.id}:{wl.generation}:{victim.id}:{victim.generation}",
                        reason=f"reclaiming borrowed capacity for {wl.created_by} (workload {wl.id})"[:500],
                        grace_seconds=grace,
                        requested_by=wl.created_by,
                    )
                except ConflictError:
                    continue
                reclaimed_victims.append(updated)
            if not reclaimed_victims:
                continue
            deadlines = [v.reclaim_deadline_at for v in reclaimed_victims if v.reclaim_deadline_at is not None]
            now_after = rec.utcnow()
            deadline_at = (
                max(deadlines) if deadlines else now_after + timedelta(seconds=self.settings.default_reclaim_grace_s)
            )
            async with self.repository.transaction() as tx:
                cur_owner = await tx.get_workload(wl.id)
                if cur_owner is not None and cur_owner.state is _WS.PENDING:
                    await self._mark_reclaim_waiting(
                        tx, cur_owner, sorted({v.created_by for v in reclaimed_victims}), deadline_at, now_after
                    )
            reclaimed_waiting.add(wl.id)
        return reclaimed_waiting

    async def _record_infeasibilities(self, result: _dom.SchedulingResult) -> None:
        if not result.infeasibilities:
            return
        reclaimed_waiting = await self._auto_reclaim_for_infeasible_owners(result)
        now = rec.utcnow()
        reason_by_id = {
            f.workload_id: f"{f.code.value}: {f.message}"
            for f in result.infeasibilities
            if f.workload_id not in reclaimed_waiting
        }
        if not reason_by_id:
            return
        pending_by_id = {w.id: w for w in await self._cached_pending_workloads()}
        candidates = [
            wid for wid, r in reason_by_id.items() if _can_update_infeasibility(pending_by_id.get(wid), r, now)
        ]
        if not candidates:
            return
        async with self.repository.transaction() as tx:
            reg_owners = {
                c.autoscale_request_workload_id
                for c in await tx.list_cells(state=_CS.REGISTERING)
                if c.autoscale_request_workload_id is not None
            }
            for wid in candidates:
                wl = await tx.get_workload(wid)
                reason = reason_by_id[wid]
                if not _can_update_infeasibility(wl, reason, now) or wl.id in reg_owners:
                    continue
                assert wl is not None
                await tx.put_workload(wl.model_copy(update={"scheduling_reason": reason, "updated_at": rec.utcnow()}))

    async def _sync_autoscale_block(
        self,
        workloads: tuple[rec.WorkloadRecord, ...],
        blocked_ids: frozenset[str],
        *,
        block_reason: rec.AutoscaleBlockReason,
        scheduling_reason: str,
        clear_admission_denial: bool = False,
        check_reason_on_set: bool = False,
    ) -> None:
        if not (pending := tuple(sorted({w.id for w in workloads if w.state is _WS.PENDING}))):
            return
        async with self.repository.transaction() as tx:
            for wid in pending:
                wl = await tx.get_workload(wid)
                if wl is None or wl.state is not _WS.PENDING:
                    continue
                blocked = wl.id in blocked_ids
                already = wl.autoscale_block_reason is block_reason
                if blocked:
                    if already and (not check_reason_on_set or wl.scheduling_reason == scheduling_reason):
                        continue
                    upd: dict[str, object] = {
                        "autoscale_block_reason": block_reason,
                        "scheduling_reason": scheduling_reason,
                        "updated_at": rec.utcnow(),
                    }
                elif already:
                    upd = {
                        "autoscale_block_reason": None,
                        "scheduling_reason": None if wl.scheduling_reason == scheduling_reason else wl.scheduling_reason,
                        "updated_at": rec.utcnow(),
                    }
                else:
                    continue
                if clear_admission_denial:
                    upd["queue_admission_denial"] = None
                await tx.put_workload(wl.model_copy(update=upd))

    async def _record_acquisition_exhausted(
        self, workloads: tuple[rec.WorkloadRecord, ...], exhausted_workload_ids: frozenset[str]
    ) -> None:
        await self._sync_autoscale_block(
            workloads,
            exhausted_workload_ids,
            block_reason=_BR.CAPACITY_ACQUISITION_EXHAUSTED,
            scheduling_reason=_sup._ACQUISITION_EXHAUSTED_SCHEDULING_REASON,
        )

    async def _record_autoscale_quota_blocks(
        self, workloads: tuple[rec.WorkloadRecord, ...], blocked_workload_ids: frozenset[str]
    ) -> None:
        await self._sync_autoscale_block(
            workloads,
            blocked_workload_ids,
            block_reason=_BR.SHARED_TPU_QUOTA,
            scheduling_reason=_sup._SHARED_TPU_QUOTA_SCHEDULING_REASON,
            clear_admission_denial=True,
            check_reason_on_set=True,
        )
