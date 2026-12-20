# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.domain import Infeasibility, InfeasibilityCode
from eyvan.domain.governance import requested_tpu_units
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.local_limits import LocalLimits
from eyvan.server.service.scheduling import automatic, resolved_for_pool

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

    async def _automatic_submitter(
        self, tx: s.RepositorySession, subject: str, org_id: str, project_id: str
    ) -> s.rec.UserRecord | None:
        """Return the enabled account with durable submit authority, independent of request credentials."""
        user = await tx.get_user(subject)
        if user is None or user.disabled:
            return None
        roles = await tx.list_role_grants(subject=subject)
        now = s.utcnow()
        grants = tuple(r.grant for r in roles if r.active_at(now))
        if not grants:
            return None
        live = s.Principal(subject=subject, grants=grants)
        return user if self._allows(live, s.Permission.SUBMIT, org_id, project_id) else None

    async def _automatic_access(self, tx, subject, org, project, pools):
        """Resolve live authority from the repository, not a queued principal or a fleet label."""
        if self.automatic_capacity is None:
            return {}
        matching = [
            p
            for p in pools
            if p.enabled
            and p.max_cells
            and automatic(p)
            and p.owner_org_id == org
            and p.automatic_project_id == project
            and p.capacity_class is s.rec.CapacityClass.SPOT
            and self.automatic_capacity.allows(p, org, project)
        ]
        if not matching:
            return {}
        try:
            await self._require_registered_scope(tx, org, project)
        except s.ConflictError:
            return {}
        policy = await tx.get_policy(org, project)
        user = await self._automatic_submitter(tx, subject, org, project)
        if user is None:
            return {}
        return {
            p.id: p
            for p in matching
            if (user.allowed_fleets is None or p.fleet_name in user.allowed_fleets)
            and (
                policy is None
                or (
                    (not policy.allowed_providers or p.provider in policy.allowed_providers)
                    and (not policy.allowed_regions or p.region in policy.allowed_regions)
                    and (not policy.allowed_capacity_classes or p.capacity_class in policy.allowed_capacity_classes)
                    and p.accelerator_type not in policy.denied_accelerator_types
                )
            )
        }

    async def _visible_capacity(self, tx, principal, org, project):
        pools = await tx.list_capacity_pools()
        allowed = await self._automatic_access(tx, principal.subject, org, project, pools)
        return [p for p in pools if not automatic(p) or p.id in allowed]

    async def _require_automatic_placement(self, tx, job, cells):
        """Fence commits and dispatch even when no scheduler ran (e.g. direct lease or retry)."""
        if job.resolved_pool_id is None:
            if any(automatic(c) for c in cells):
                raise s.ConflictError("automatic placement requires an admitted request")
            for pid in sorted({c.pool_id for c in cells if c.pool_id}):
                if (parent := await tx.get_capacity_pool(pid)) and automatic(parent):
                    raise s.ConflictError("missing automatic cell ownership")
            return
        pool = await tx.get_capacity_pool(job.resolved_pool_id)
        if (
            pool is None
            or not pool.enabled
            or not resolved_for_pool(job, pool)
            or any(not s.cap_plan.cell_matches_pool(c, pool) for c in cells)
            or (
                automatic(pool)
                and not await self._automatic_access(tx, job.created_by, job.org_id, job.project_id, [pool])
            )
        ):
            raise s.ConflictError("reviewed capacity is unavailable for this workload")

    async def _screen_supply(self, tx, cells):
        # Keep leased cells for accounting, but don't schedule against stale or
        # partially restored templates, even if the labels still look current.
        if not any(c.pool_id or automatic(c) for c in cells):
            return cells
        pools = {p.id: p for p in await tx.list_capacity_pools() if automatic(p)}
        screened = []
        for cell in cells:
            pool = pools.get(cell.pool_id)
            if cell.state is s.CellState.READY and (pool is not None or automatic(cell)):
                if pool is None or not pool.enabled or not s.cap_plan.cell_matches_pool(cell, pool):
                    cell = cell.model_copy(update={"state": s.CellState.DRAINING})
            screened.append(cell)
        return screened

    async def _screen_local_queue(self, tx, workloads, policies, *, users=None):
        """Before either scheduler backend, suppress only ineligible pending jobs for this pass."""
        view = await LocalLimits.load(tx, self.authorizer, now=s.utcnow()) if self.governance_enabled else None
        resolved = [w for w in workloads if w.state is s.WorkloadState.PENDING and w.resolved_pool_id is not None]
        if not resolved and not (view and view.subjects):
            return workloads, {}
        users = users if users is not None else await tx.list_users()
        blocked = view.refusals(workloads, users, policies) if view else {}
        owners = {u.subject: u for u in users}
        if resolved:
            pools = {p.id: p for p in await tx.list_capacity_pools()}
            access = {}
            by_scope = {(p.org_id, p.project_id): p for p in policies}
            for job in resolved:
                key = (job.created_by, job.org_id, job.project_id)
                pool = pools.get(job.resolved_pool_id)
                if pool and automatic(pool):
                    if key not in access:
                        access[key] = await self._automatic_access(tx, *key, pools.values())
                    pool = access[key].get(job.resolved_pool_id)
                try:
                    if pool is None or not pool.enabled or not resolved_for_pool(job, pool):
                        raise s.ConflictError("reviewed capacity is unavailable for this workload")
                    if policy := by_scope.get((job.org_id, job.project_id)):
                        if view:
                            allowance = view.resolve(owners.get(job.created_by), job.org_id, job.project_id, job.spec)
                            policy = allowance.policy(policy)
                        self._validate_workload_policy(job.spec, policy)
                except (s.ConflictError, s.InputError) as exc:
                    blocked[job.id] = Infeasibility(job.id, InfeasibilityCode.HARD_CONSTRAINT, str(exc))
        failures = {w.id: blocked[w.id] for w in workloads if w.schedulable and w.id in blocked}
        eligible = [
            view.planning_record(w, owners.get(w.created_by)) if view else w for w in workloads if w.id not in blocked
        ]
        return eligible, failures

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

    async def _load_policy_context(
        self, tx, *, budgets=None, quotas=None, policies=None, now=None
    ) -> dict[str, s.tp.Any]:
        moment = now or s.utcnow()
        calendar = await self._reservation_calendar(tx, moment)
        return {
            "now": moment,
            **({"calendar": calendar} if calendar is not None else {}),
            "budgets": await tx.list_budgets() if budgets is None else budgets,
            "quotas": await tx.list_quotas() if quotas is None else quotas,
            "policies": await tx.list_policies() if policies is None else policies,
            "grants": await tx.list_budget_grants() if self.plane_id else [],
            "quota_grants": await tx.list_quota_grants() if self.plane_id else [],
            "plane_id": self.plane_id,
        }

    async def _load_scheduling_snapshot(self, tx):
        """Use the same queue and accounting for fleet reconciliation and a late apply fence."""
        leases = await tx.list_leases(states=s.ACTIVE_LEASE_STATES)
        by_id = {w.id: w for w in await tx.list_workloads(states=_NON_TERMINAL_STATES)}
        for wid in sorted({ls.workload_id for ls in leases} - by_id.keys()):
            if owner := await tx.get_workload(wid):
                by_id[wid] = owner
        ctx = await self._load_policy_context(tx)
        workloads, blocked = await self._screen_local_queue(tx, list(by_id.values()), ctx["policies"])
        calendar = ctx.get("calendar")
        # A claim (including a no-show) cannot be satisfied by virtual supply.
        claimants = {w.id for w in by_id.values() if calendar.claim(w) is not None} if calendar else set()
        return {
            "policy_context": ctx,
            "claimants": claimants,
            "demand_workloads": [w for w in workloads if w.id not in claimants] if claimants else workloads,
            "pools": await tx.list_capacity_pools(),
            "leases": leases,
            "workloads": workloads,
            "local_blocks": blocked,
            "cells": await tx.list_cells(),
        }

    def _simulate_schedule(self, snap, cells, now):
        ctx = snap["policy_context"]
        calendar = ctx.get("calendar")
        # Don't consume a named pool's free-supply counter with a held cell.
        # Keep leased cells for accounting, and expose real READY holds only
        # to the calendar-aware scheduler (including proven backfill).
        held = set(calendar.held) - {ls.cell_id for ls in snap["leases"]} if calendar else set()
        sim = s.cap_plan.CapacitySimulation.build(
            tuple(snap["pools"]),
            tuple(c for c in cells if c.id not in held) if held else tuple(cells),
            tuple(snap["demand_workloads"]),
            tuple(snap["leases"]),
            now,
            policies=tuple(ctx["policies"]),
        )
        supply = sim.cells
        if held:
            supply += tuple(c for c in cells if c.id in held and c.state is s.CellState.READY)
        assert self.scheduler is not None
        result = self.scheduler.schedule(snap["workloads"], supply, leases=snap["leases"], **{**ctx, "now": now})
        return sim, result

    def _plan_capacity(self, snap, cells, now, *, race_width=1):
        pools = tuple(snap["pools"])
        cells_by_pool = {p.id: [] for p in pools}
        for cell in cells:
            if cell.pool_id in cells_by_pool:
                cells_by_pool[cell.pool_id].append(cell)
        sim, result = self._simulate_schedule(snap, cells, now)
        demand = sim.demand(pools, tuple(snap["leases"]), result, tuple(snap["demand_workloads"]), now, race_width)
        if calendar := snap["policy_context"].get("calendar"):
            held = set(calendar.held)
            for pid, members in cells_by_pool.items():
                if reserved := held.intersection(c.id for c in members):
                    demand[pid] = s.replace(demand[pid], real_cell_ids=demand[pid].real_cell_ids | reserved)
        planner = s.cap_plan.CapacityPlanner(pools, cells_by_pool, now)
        return sim, planner, planner.plan(demand)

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
        cells = await self._screen_supply(tx, cells)
        leases = await tx.list_leases()
        policy_ctx = await self._load_policy_context(tx)
        cands, _ = await self._screen_local_queue(tx, cands, policy_ctx["policies"])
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
            cells = await self._screen_supply(tx, cells)
            policy_ctx = await self._load_policy_context(tx)
            users = await tx.list_users() if self.governance_enabled else []
            workloads, blocked = await self._screen_local_queue(tx, workloads, policy_ctx["policies"], users=users)
        result = self._plan_queue(workloads, cells, leases, policy_ctx, users)
        if blocked:
            result = s.replace(result, infeasibilities=result.infeasibilities + tuple(blocked.values()))
        return result

    def _plan_queue(self, workloads, cells, leases, policy_ctx, users):
        """Use identical guarantee ordering for reconciliation and a contested lease commit."""
        result = None
        if self.governance_enabled and users:
            if guaranteed_by_user := {
                u.subject: u.guaranteed_tpu_units for u in users if (u.guaranteed_tpu_units or 0) > 0
            }:
                non_pending, guaranteed_pending, borrowing_pending = _partition_guaranteed(workloads, guaranteed_by_user)
                if borrowing_pending and any(requested_tpu_units(w.spec) > 0 for w in guaranteed_pending):
                    result = self._schedule_guaranteed_before_borrowed(
                        non_pending, guaranteed_pending, borrowing_pending, cells, leases, policy_ctx
                    )
        if result is None:
            result = self.scheduler.schedule(workloads, cells, leases=leases, **policy_ctx)
        return result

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
            cells = await self._screen_supply(tx, cells)
            leases = await tx.list_leases()
            policy_ctx = await self._load_policy_context(tx)
            workloads, blocked = await self._screen_local_queue(tx, workloads, policy_ctx["policies"])
            if wl.id in blocked:
                failure = blocked[wl.id]
                return s.rec.WorkloadExplanation(
                    **s._explain_base(wl), placeable=False, code=failure.code, message=failure.message
                )
            pools = await self._visible_capacity(tx, principal, wl.org_id, wl.project_id)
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
