# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.records import CellStageState
from eyvan.server.persistence.base import LeaseAlreadyExists
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.scheduling import automatic

_GROUP_ID_FIELDS = (
    "id",
    "workload_id",
    "org_id",
    "project_id",
    "group_id",
    "group_index",
    "generation",
    "cell_id",
    "cell_generation",
    "fencing_token",
)


async def _validate_pending_wl(service, tx, leader: s.LeaseRecord, *, prefix: str) -> s.WorkloadRecord:
    wl = await service._require_workload(tx, leader.workload_id)
    await service._lock_admission_scope(tx, wl.org_id, wl.project_id)
    if (wl.org_id, wl.project_id) != (leader.org_id, leader.project_id):
        raise s.InputError(f"{prefix} scope does not match its workload")
    if wl.state is not s.WorkloadState.PENDING:
        raise s.ConflictError(f"workload {wl.id!r} is {wl.state.value}, not pending")
    if wl.preemption_id is not None:
        raise s.ConflictError("workload is reserved by an executing preemption plan")
    return wl


async def _validate_cells(service, tx, wl: s.WorkloadRecord, members) -> dict[str, s.CellRecord]:
    cells: dict[str, s.CellRecord] = {}
    for m in sorted(members, key=lambda member: member.cell_id):
        if m.state is not s.LeaseState.PENDING or m.settled_at is not None:
            raise s.ConflictError("each new lease must be pending and unsettled")
        cell = s.require_record(await tx.get_cell(m.cell_id), "cell", m.cell_id)
        if cell.state is not s.CellState.READY:
            raise s.ConflictError(f"cell {m.cell_id!r} is {cell.state.value}, not ready for a new lease")
        if m.cell_generation != cell.generation:
            raise s.ConflictError(
                f"lease cell generation {m.cell_generation} does not match cell generation {cell.generation}"
            )
        service._require_autoscale_request_ownership(cell, wl.id)
        await service._require_no_asset_eviction(tx, wl, cell)
        cells[cell.id] = cell
    if wl.spec.placement is s.PlacementMode.ELASTIC:
        packed = sum(c.worker_count for c in cells.values())
        if packed != wl.spec.worker_count:
            raise s.ConflictError(
                f"elastic workload requires {wl.spec.worker_count} workers across its cells, not {packed}"
            )
    elif wl.spec.cell_group_count != len(cells):
        raise s.ConflictError(f"workload requires {wl.spec.cell_group_count} cells, not {len(cells)}")
    return cells


async def _revalidate(service, tx, wl: s.WorkloadRecord, members, *, is_group: bool) -> None:
    if service.scheduler is None:
        # Without a placement decision there is no evidence that sharing a cell is safe.
        # Calendar expiry alone does not confirm the previous occupant has stopped.
        requested = {m.cell_id for m in members}
        if any(ls.cell_id in requested for ls in await tx.list_leases(states=s.ACTIVE_LEASE_STATES)):
            raise s.ConflictError("cannot admit a lease on an occupied cell without scheduler validation")
        return
    if service.governance_enabled:
        await service._require_registered_scope(tx, wl.org_id, wl.project_id)
    policy = await tx.get_policy(wl.org_id, wl.project_id)
    budget = await tx.get_budget(wl.org_id, wl.project_id)
    active = [c for c in await tx.list_leases() if c.state in s.ACTIVE_LEASE_STATES]
    active_ids = {a.workload_id for a in active}
    jobs = await tx.list_workloads()
    # An edit can change the winning band. Even without an edit, FIFO aging can
    # change the head of this principal's queue between proposal and commit.
    contested = any(
        w.state is s.WorkloadState.PENDING
        and w.schedulable
        and (w.priority_change or (w.id != wl.id and w.created_by == wl.created_by))
        for w in jobs
    )
    if contested:
        ctx = await service._load_policy_context(tx)
        wls = [w for w in jobs if w.state is not s.WorkloadState.PENDING or w.preemption_id is None]
        users = await tx.list_users() if service.governance_enabled else []
    else:
        ctx = await service._load_policy_context(
            tx,
            budgets=() if budget is None else (budget,),
            quotas=await tx.list_quotas(org_id=wl.org_id),
            policies=() if policy is None else (policy,),
        )
        wls = [w for w in jobs if w.id == wl.id or w.id in active_ids]
        users = None
    wls, blocked = await service._screen_local_queue(tx, wls, ctx["policies"], users=users)
    if wl.id in blocked:
        raise s.ConflictError(blocked[wl.id].message)
    supply = await service._screen_supply(tx, await tx.list_cells())
    validation = service._plan_queue(wls, supply, active, ctx, users)
    placement = next((c for c in validation.placements if c.workload_id == wl.id), None)
    prefix = "lease group" if is_group else "lease"
    infeas = next((f.message for f in validation.infeasibilities if f.workload_id == wl.id), None)
    if not is_group:
        ls = members[0]
        if placement is None or len(placement.all_leases) != 1 or placement.lease.cell_id != ls.cell_id:
            raise s.ConflictError(infeas or "placement decision is no longer immediately admissible")
        if placement.lease.lease_id != ls.id:
            raise s.ConflictError("lease identifier does not match the current placement decision")
        if tuple(ls.tpu_chips or ()) != placement.lease.tpu_chips:
            raise s.ConflictError("lease TPU chips do not match the current placement decision")
        pairs = ((ls, placement.lease),)
    else:
        if placement is None or len(placement.all_leases) != len(members):
            raise s.ConflictError(infeas or "pod group placement is no longer immediately admissible")
        expected = {c.lease_id: c for c in placement.all_leases}
        if set(expected) != {m.id for m in members}:
            raise s.ConflictError("lease group identifiers do not match the current placement decision")
        pairs = tuple((m, expected[m.id]) for m in members)
    for m, cand in pairs:
        if is_group and cand.cell_id != m.cell_id:
            raise s.ConflictError("lease group cell does not match the current placement decision")
        if m.resources != wl.spec.gang:
            raise s.ConflictError(f"{prefix} resources do not match the current workload gang")
        if m.hourly_cost != float(cand.hourly_cost) or m.reserved_cost != float(cand.reserved_cost):
            raise s.ConflictError(f"{prefix} cost does not match current cell pricing")
        if {k: v for k, v in s._resource_quantities(m.resource_hours_reserved).items() if v} != {
            k: float(v) for k, v in cand.resource_hours_reserved.items()
        }:
            raise s.ConflictError(f"{prefix} resource-hour reservation is stale")


class LeasesMixin:
    """Transactional leases operations."""

    @staticmethod
    async def _require_no_asset_eviction(tx, workload: s.WorkloadRecord, cell: s.CellRecord) -> None:
        for asset in sorted(set(workload.spec.named_assets)):
            stage = await tx.get_cell_stage(cell.id, asset)
            if stage is not None and stage.cell_generation == cell.generation and stage.state is CellStageState.EVICTING:
                raise s.ConflictError(f"cell {cell.id!r} has an unresolved asset eviction")

    async def _commit_leased_workload(
        self,
        tx,
        principal,
        workload,
        members,
        cells,
        *,
        now=None,
        action="workload.leased",
        wl_payload=None,
        group_meta=False,
    ) -> s.WorkloadRecord:
        leader = members[0]
        multi = len(members) > 1
        # Keep PostgreSQL advisory locks ordered. SQLite repositories share no
        # such lock, so the insert below must enforce uniqueness at write time.
        identifiers = {member.id for member in members}
        if len(identifiers) != len(members):
            raise s.ConflictError("lease group members must have distinct lease identifiers")
        for lease_id in sorted(identifiers):
            await tx.get_idempotency("fleet", "lease.identifier", lease_id)
            if await tx.get_lease(lease_id) is not None:
                raise s.ConflictError("lease identifier already exists")
        # Also covers atomic expansion, which bypasses the standalone lease validator.
        landed = [cells[m.cell_id] for m in members]
        if self.scheduler is None and any(automatic(cell) for cell in landed):
            raise s.ConflictError("automatic capacity requires scheduler validation")
        reviewed_price = await self._require_current_placement(tx, workload, landed)
        # A cell can be in budget while a caller supplies a much cheaper lease.
        # Only scheduler revalidation binds the ledger to the actual allocation.
        if self.scheduler is None and (reviewed_price or workload.training_output is not None):
            raise s.ConflictError("reviewed lease charges require scheduler validation")
        await self._require_automatic_placement(tx, workload, landed)
        moment = now or s.utcnow()
        if (approval := workload.training_output) is not None:
            prior = await tx.list_leases(workload_id=workload.id)
            if approval.expired(s.utcnow()):
                raise s.ConflictError("Training evaluation approval expired before placement")
            estimates = [m.reserved_cost for m in members]
            total = s.costing.total(*(ls.settled_cost for ls in prior), *estimates)
            if any(cost <= 0 for cost in estimates) or total > approval.max_estimated_cost_usd:
                raise s.ConflictError("Lease would exceed the approved evaluation estimate or is unpriced")
            if any(cells[m.cell_id].capacity_class is not s.rec.CapacityClass.SPOT for m in members):
                raise s.ConflictError("Training evaluation requires Spot capacity")
            for member in members:
                cell = cells[member.cell_id]
                if s.accelerator_unit_price(cell.unit_prices, capacity=cell.capacity) is None:
                    raise s.ConflictError("Training evaluation requires a priced accelerator")
        await self._activate_reservation(tx, principal, workload, [cells[m.cell_id] for m in members])
        admitted = await self._transition_workload(
            tx, principal, workload, s.WorkloadState.ADMITTED, "workload.admitted"
        )
        s.ensure_workload_transition(admitted.state, s.WorkloadState.LEASED)
        for m in members:
            await self._clear_autoscale_request_ownership(tx, cells[m.cell_id], admitted.id, moment)
            try:
                await tx.insert_lease(m)
            except LeaseAlreadyExists as exc:
                raise s.ConflictError("lease identifier already exists") from exc
        upd = {
            "state": s.WorkloadState.LEASED,
            "lease_id": leader.id,
            "lease_ids": tuple(m.id for m in members) if multi else (),
            "dispatch_reservation": None,
            "preemption_id": None,
            # Retire the owner's wait in the admission commit, never after dispatch can begin.
            "reclaim_deadline_at": None,
            "reclaim_requested_by": None,
            "autoscale_block_reason": None,
            "queue_admission_denial": None,
            "scheduling_reason": None,
            "updated_at": moment,
        }
        updated = admitted.model_copy(update=upd)
        await tx.put_workload(updated)
        extra = {"lease_ids": [m.id for m in members], "cell_ids": [m.cell_id for m in members]} if multi else {}
        dispatch = {"workload_id": updated.id, "lease_id": leader.id, "cell_id": leader.cell_id, **extra}
        await self._outbox(
            tx,
            "workload.dispatch",
            "workload",
            updated.id,
            f"dispatch:{leader.id}:{leader.generation}",
            leader.generation,
            dispatch,
        )
        for m in members:
            ev: s.JsonObject = {
                "workload_id": m.workload_id,
                "cell_id": m.cell_id,
                **({"group_id": m.group_id, "group_index": m.group_index} if group_meta else {}),
            }
            sc = (m.org_id, m.project_id)
            await self._audit_scoped(
                tx, principal, "lease", m.id, "lease.created", ev, scope=sc, states=(None, m.state.value)
            )
        ev_wl = (
            wl_payload
            if wl_payload is not None
            else ({"lease_ids": list(updated.lease_ids)} if multi else {"lease_id": leader.id})
        )
        await self._audit(
            tx, principal, updated, action, ev_wl, previous_state=admitted.state.value, new_state=updated.state.value
        )
        return updated

    async def create_lease(
        self, principal: s.Principal, lease: s.LeaseRecord, *, idempotency_key: str
    ) -> tuple[s.LeaseRecord, bool]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        scope = s._scope(lease.org_id, lease.project_id)
        key, fp = self._idemp_key_fp(
            idempotency_key, lease.model_copy(update={"created_at": s.datetime.min, "updated_at": s.datetime.min})
        )
        async with self.repository.transaction() as tx:
            if (
                stored := await self._replay_or_none(tx, scope, "lease.create", key, fp, tx.get_lease, "lease")
            ) is not None:
                return stored, True
            wl = await _validate_pending_wl(self, tx, lease, prefix="lease")
            if lease.generation != wl.generation:
                raise s.ConflictError(
                    f"lease generation {lease.generation} does not match workload generation {wl.generation}"
                )
            cells = await _validate_cells(self, tx, wl, (lease,))
            await _revalidate(self, tx, wl, (lease,), is_group=False)
            await self._commit_leased_workload(tx, principal, wl, (lease,), cells)
            await self._bind_idempotency(tx, scope, "lease.create", key, fp, lease)
            return lease, False

    async def create_lease_group(
        self, principal: s.Principal, leases: s.tp.Sequence[s.LeaseRecord], *, idempotency_key: str
    ) -> tuple[tuple[s.LeaseRecord, ...], bool]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        members = tuple(leases)
        if len(members) < 2:
            raise s.InputError("a lease group requires at least two members")
        leader = members[0]
        scope = s._scope(leader.org_id, leader.project_id)
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {"leases": [m.model_dump(mode="json", exclude={"created_at", "updated_at"}) for m in members]},
        )
        if len({m.workload_id for m in members}) != 1:
            raise s.InputError("lease group members must belong to one workload")
        if len({m.cell_id for m in members}) != len(members):
            raise s.InputError("lease group members must use distinct cells")
        if len(gids := {m.group_id for m in members}) != 1 or None in gids:
            raise s.InputError("lease group members must share a non-empty group_id")
        if tuple(m.group_index for m in members) != tuple(range(len(members))):
            raise s.InputError("lease group members must have contiguous group_index values starting at zero")
        if any((m.org_id, m.project_id) != (leader.org_id, leader.project_id) for m in members):
            raise s.InputError("lease group members must share one organization and project")
        async with self.repository.transaction() as tx:
            if (existing := await self._idempotent_resource(tx, scope, "lease.group.create", key, fp)) is not None:
                if await tx.get_workload(existing.resource_id) is None:
                    raise s.ConflictError("idempotency record points to a missing workload")
                stored = []
                for m in members:
                    if (orig := await tx.get_lease(m.id)) is None:
                        raise s.ConflictError("idempotency record points to an incomplete original lease group")
                    if existing.resource_id != m.workload_id or any(
                        getattr(orig, f) != getattr(m, f) for f in _GROUP_ID_FIELDS
                    ):
                        raise s.ConflictError("idempotency record does not match the original lease group")
                    stored.append(orig)
                return tuple(stored), True
            wl = await _validate_pending_wl(self, tx, leader, prefix="lease group")
            if any(m.generation != wl.generation for m in members):
                raise s.ConflictError("lease group generation does not match the workload generation")
            cells = await _validate_cells(self, tx, wl, members)
            await _revalidate(self, tx, wl, members, is_group=True)
            updated = await self._commit_leased_workload(tx, principal, wl, members, cells, group_meta=True)
            await self._record_idempotency(tx, scope, "lease.group.create", key, fp, "workload", updated.id)
            return members, False

    async def transition_lease(
        self, principal: s.Principal, lease_id: str, target: s.LeaseState, *, action: str = "lease.state_changed"
    ) -> s.LeaseRecord:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            lease = s.require_record(await tx.get_lease(lease_id), "lease", lease_id)
            if target not in s.ACTIVE_LEASE_STATES:
                raise s.ConflictError("ending a lease requires workload settlement or fenced finalization")
            try:
                s.ensure_lease_transition(lease.state, target)
            except s.InvalidTransition as exc:
                raise s.ConflictError(str(exc)) from exc
            now = s.utcnow()
            changes: dict[str, object] = {"state": target, "updated_at": now}
            if target is s.LeaseState.ACTIVE and lease.run_started_at is None:
                changes["run_started_at"] = now
            updated = lease.model_copy(update=changes)
            await tx.put_lease(updated)
            sc = (lease.org_id, lease.project_id)
            await self._audit_scoped(
                tx, principal, "lease", lease.id, action, scope=sc, states=(lease.state.value, target.value)
            )
            return updated
