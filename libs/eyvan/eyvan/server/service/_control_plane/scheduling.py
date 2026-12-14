# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.domain.governance import requested_tpu_units
from eyvan.server.service._control_plane import shared as s

_NON_TERMINAL_STATES = frozenset(st for st in s.WorkloadState if st not in s.TERMINAL_WORKLOAD_STATES)
_GUARANTEE_USAGE_STATES = _NON_TERMINAL_STATES - {s.WorkloadState.PENDING}
_NON_DELETED_CELL_STATES = frozenset(st for st in s.CellState if st is not s.CellState.DELETED)


def _partition_guaranteed(workloads, guaranteed_by_user: dict[str, int]):
    non_pending = []
    pending = []
    in_use = {}
    for w in workloads:
        if w.coordination_kind is None and w.state is s.WorkloadState.PENDING and w.schedulable:
            pending.append(w)
        else:
            non_pending.append(w)
            if (
                w.coordination_kind is None
                and w.state in _GUARANTEE_USAGE_STATES
                and (u := requested_tpu_units(w.spec)) > 0
            ):
                in_use[w.created_by] = in_use.get(w.created_by, 0) + u
    claimed = {}
    guaranteed = []
    borrowing = []
    for w in sorted(pending, key=lambda x: (x.reclaim_deadline_at is None, x.created_at, x.id)):
        units = requested_tpu_units(w.spec)
        if units <= 0:
            guaranteed.append(w)
            continue
        cap = guaranteed_by_user.get(w.created_by, 0)
        if cap > 0 and in_use.get(w.created_by, 0) + claimed.get(w.created_by, 0) + units <= cap:
            claimed[w.created_by] = claimed.get(w.created_by, 0) + units
            guaranteed.append(w)
        else:
            borrowing.append(w)
    return non_pending, guaranteed, borrowing


class SchedulingMixin:
    """Transactional scheduling operations."""

    @staticmethod
    def _lease_from_proposal(wl, prop, cell, expires_at: s.datetime, **extra) -> s.LeaseRecord:
        return s.LeaseRecord(
            id=prop.lease_id,
            workload_id=wl.id,
            cell_id=prop.cell_id,
            cell_generation=cell.generation,
            org_id=wl.org_id,
            project_id=wl.project_id,
            resources=wl.spec.gang,
            hourly_cost=float(prop.hourly_cost),
            reserved_cost=float(prop.reserved_cost),
            resource_hours_reserved=s._reserved_resource_hours(prop.resource_hours_reserved),
            generation=wl.generation,
            expires_at=expires_at,
            **extra,
        )

    async def _load_policy_context(self, tx, *, budgets=None, quotas=None, policies=None) -> dict[str, s.tp.Any]:
        return {
            "budgets": await tx.list_budgets() if budgets is None else budgets,
            "quotas": await tx.list_quotas() if quotas is None else quotas,
            "policies": await tx.list_policies() if policies is None else policies,
            "grants": await tx.list_budget_grants() if self.plane_id else [],
            "quota_grants": await tx.list_quota_grants() if self.plane_id else [],
            "plane_id": self.plane_id,
        }

    async def _schedule_for_group(self, tx, wanted: set[str], *, auth_principal=None, live_cells_only: bool = False):
        assert self.scheduler is not None
        cands = []
        for wl in await tx.list_workloads():
            if wl.id in wanted:
                if auth_principal is not None:
                    self._auth(auth_principal, s.Permission.READ, wl.org_id, wl.project_id)
                cands.append(wl.model_copy(update={"schedulable": True}))
            elif wl.state is not s.WorkloadState.PENDING or wl.preemption_id is None:
                cands.append(wl)
        cells = [c for c in await tx.list_cells() if not live_cells_only or c.state is not s.CellState.DELETED]
        leases = await tx.list_leases()
        policy_ctx = await self._load_policy_context(tx)
        return self.scheduler.schedule(cands, cells, leases=leases, **policy_ctx), {c.id: c for c in cells}

    async def schedule_once(
        self,
        principal: s.Principal,
        *,
        preloaded: tuple[list[s.WorkloadRecord], list[s.CellRecord], list[s.LeaseRecord]] | None = None,
    ):
        """Return one pure scheduling plan without committing its proposed leases."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if self.scheduler is None:
            raise s.InputError("a scheduling service is not configured")
        if preloaded is not None:
            raw_wls, pre_cells, pre_leases = preloaded
            workloads = [w for w in raw_wls if w.state is not s.WorkloadState.PENDING or w.preemption_id is None]
            loaded_ids = {w.id for w in workloads}
            if not ({ls.workload_id for ls in pre_leases} - loaded_ids) and not any(
                w.state is s.WorkloadState.PENDING and w.schedulable for w in workloads
            ):
                return s.SchedulingResult(placements=(), infeasibilities=(), preemptions=(), considered_order=())
        async with s.read_view(self.repository) as tx:
            if preloaded is not None:
                cells = pre_cells
                leases = pre_leases
            else:
                raw = await tx.list_workloads(states=_NON_TERMINAL_STATES)
                workloads = [w for w in raw if w.state is not s.WorkloadState.PENDING or w.preemption_id is None]
                leases = await tx.list_leases(states=s.ACTIVE_LEASE_STATES)
                loaded_ids = {w.id for w in workloads}
                cells = []
            for missing_id in sorted({ls.workload_id for ls in leases} - loaded_ids):
                if (owner := await tx.get_workload(missing_id)) is not None:
                    workloads.append(owner)
                    loaded_ids.add(owner.id)
            if not any(w.state is s.WorkloadState.PENDING and w.schedulable for w in workloads):
                for ls in leases:
                    if ls.workload_id not in loaded_ids:
                        raise ValueError(f"active lease {ls.id!r} references a missing workload")
                return s.SchedulingResult(placements=(), infeasibilities=(), preemptions=(), considered_order=())
            if preloaded is None:
                cells = await tx.list_cells(states=_NON_DELETED_CELL_STATES)
            policy_ctx = await self._load_policy_context(tx)
            users = await tx.list_users() if self.governance_enabled else []
        if self.governance_enabled and users:
            if guaranteed_by_user := {
                u.subject: u.guaranteed_tpu_units for u in users if (u.guaranteed_tpu_units or 0) > 0
            }:
                non_pending, guaranteed_pending, borrowing_pending = _partition_guaranteed(workloads, guaranteed_by_user)
                if borrowing_pending and any(requested_tpu_units(w.spec) > 0 for w in guaranteed_pending):
                    return self._schedule_guaranteed_before_borrowed(
                        non_pending, guaranteed_pending, borrowing_pending, cells, leases, policy_ctx
                    )
        return self.scheduler.schedule(workloads, cells, leases=leases, **policy_ctx)

    def _schedule_guaranteed_before_borrowed(
        self, non_pending, guaranteed_pending, borrowing_pending, cells, leases, policy_ctx
    ):
        assert self.scheduler is not None
        first = self.scheduler.schedule([*non_pending, *guaranteed_pending], cells, leases=leases, **policy_ctx)
        by_id = {w.id: w for w in guaranteed_pending}
        cell_by_id = {c.id: c for c in cells}
        prov_wls = []
        prov_leases = []
        claimed_cells = {p.cell_id for p in first.preemptions}
        expires_at = s.utcnow() + s.timedelta(seconds=60)
        for decision in first.placements:
            if (wl := by_id.get(decision.workload_id)) is None:
                continue
            protected = wl.spec.model_copy(
                update={"capacity_class": s.rec.CapacityClass.ON_DEMAND, "checkpointable": False}
            )
            prov_wls.append(wl.model_copy(update={"state": s.WorkloadState.LEASED, "spec": protected}))
            for prop in decision.all_leases:
                if (cell := cell_by_id.get(prop.cell_id)) is None:
                    continue
                claimed_cells.add(prop.cell_id)
                prov_leases.append(
                    self._lease_from_proposal(
                        wl,
                        prop,
                        cell,
                        expires_at,
                        state=s.LeaseState.ACTIVE,
                        fencing_token="provisional",
                        tpu_chips=prop.tpu_chips or None,
                    )
                )
        second = self.scheduler.schedule(
            [*non_pending, *prov_wls, *borrowing_pending], cells, leases=[*leases, *prov_leases], **policy_ctx
        )
        return s.SchedulingResult(
            placements=first.placements + second.placements,
            preemptions=first.preemptions + tuple(p for p in second.preemptions if p.cell_id not in claimed_cells),
            infeasibilities=first.infeasibilities + second.infeasibilities,
            considered_order=first.considered_order + second.considered_order,
        )

    @staticmethod
    async def _workload_delivery(tx, workload: s.WorkloadRecord) -> s.OutboxRecord | None:
        try:
            cmds = await tx.list_outbox_for_aggregates("workload", {workload.id: workload.generation})
        except Exception:
            return None
        live = (
            s._LIVE_OUTBOX_STATES
            if workload.state in s.TERMINAL_WORKLOAD_STATES
            else s._LIVE_OUTBOX_STATES | {s.OutboxState.FAILED}
        )
        moving = [c for c in cmds if c.state in live]
        return max(moving, key=lambda c: c.updated_at) if moving else None

    async def explain_workload(self, principal: s.Principal, workload_id: str) -> s.rec.WorkloadExplanation:
        if self.scheduler is None:
            raise s.InputError("a scheduling service is not configured")
        async with self._read_session() as tx:
            wl = await self._require_readable_workload(tx, principal, workload_id)
            if wl.state is not s.WorkloadState.PENDING:
                delivery = await self._workload_delivery(tx, wl)
                msg = f"workload is {wl.state.value}; only pending workloads are scheduled"
                if delivery is not None and delivery.attempts > 1:
                    msg = (
                        f"workload is {wl.state.value}; its {delivery.topic} command has failed "
                        f"{delivery.attempts} time(s) and is being retried"
                    )
                return s.rec.WorkloadExplanation(
                    **s._explain_base(wl),
                    placeable=False,
                    message=msg,
                    delivery_state=None if delivery is None else delivery.state.value,
                    delivery_attempts=0 if delivery is None else delivery.attempts,
                    delivery_error=None if delivery is None else delivery.last_error,
                )
            workloads = [
                c for c in await tx.list_workloads() if c.state is not s.WorkloadState.PENDING or c.preemption_id is None
            ]
            cells = [c for c in await tx.list_cells() if c.state is not s.CellState.DELETED]
            leases = await tx.list_leases()
            policy_ctx = await self._load_policy_context(tx)
            pools = await tx.list_capacity_pools()
        exp = s._explain_from_scheduling_result(
            wl, self.scheduler.schedule(workloads, cells, leases=leases, **policy_ctx)
        )
        if zones := s.cap_plan.candidate_zone_report(wl, pools, cells, leases, now=s.utcnow()):
            exp = exp.model_copy(update={"candidate_zones": tuple(s.rec.CandidateZone.model_validate(z) for z in zones)})
        if exp.placeable:
            return exp
        prov = tuple(
            sorted(
                c.id
                for c in cells
                if c.autoscale_request_workload_id == wl.id and c.state in {s.CellState.REGISTERING, s.CellState.READY}
            )
        )
        if not prov:
            return exp
        msg = f"capacity is being provisioned for this workload: {', '.join(prov)}"
        return exp.model_copy(update={"provisioning_cell_ids": prov, "message": msg})

    async def resolve_locality_preferences(
        self, spec: s.WorkloadDefinition, *, now: s.datetime | None = None
    ) -> s.WorkloadDefinition:
        if not spec.named_assets or spec.preferred_cells:
            return spec
        async with self.repository.transaction() as tx:
            idx = s.locality_index(
                await tx.list_workloads(),
                await tx.list_leases(),
                now=now or s.utcnow(),
                cells=await tx.list_cells(),
                stages=await tx.list_cell_stages(assets=spec.named_assets),
            )
        preferred = s.preferred_cells_for(spec.named_assets, idx)
        return spec.model_copy(update={"preferred_cells": preferred}) if preferred else spec

    async def group_is_placeable(self, principal: s.Principal, *, member_ids: s.tp.Sequence[str]) -> bool:
        if self.scheduler is None:
            raise s.InputError("a scheduling service is not configured")
        if not (wanted := set(member_ids)):
            return False
        async with self.repository.transaction() as tx:
            result, _ = await self._schedule_for_group(tx, wanted, auth_principal=principal, live_cells_only=True)
        return wanted <= {p.workload_id for p in result.placements}
