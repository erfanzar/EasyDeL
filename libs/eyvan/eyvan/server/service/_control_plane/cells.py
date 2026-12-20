# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.capacity.drivers.base import capacity_backend_agent_family
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service._control_plane.shared import utcnow
from eyvan.server.service.errors import AcquisitionSupersededError
from eyvan.server.service.reservation_calendar import ReservationCalendar
from eyvan.server.service.scheduling import automatic

_ACTIVE_CELL_LEASE_STATES = frozenset(
    {s.LeaseState.PENDING, s.LeaseState.ACTIVE, s.LeaseState.REVOKING, s.LeaseState.QUARANTINED}
)
_PROVISION_RESET_FIELDS = (
    "provider_phase",
    "provider_failure_code",
    "provider_phase_started_at",
    "unavailable_reason",
    "last_heartbeat_at",
    "billing_started_at",
    "billing_ticked_at",
)
_DEFAULT_APPLY_OUTBOX = ("capacity.apply", None, None)


def _require_cell_gen(cell: s.CellRecord, expected: int, verb: str) -> None:
    if cell.generation != expected:
        raise s.ConflictError(f"cell {cell.id!r} is generation {cell.generation}, expected {expected} for {verb}")


async def _validate_live_cell_update(service, tx, existing: s.CellRecord, cell: s.CellRecord) -> None:
    if changed := s._changed_cell_capacity_identity(existing, cell):
        raise s.ConflictError(f"cell capacity identity cannot change before deletion: {', '.join(changed)}")
    if existing.state in {s.CellState.DRAINING, s.CellState.DELETING}:
        raise s.ConflictError(f"cannot update a {existing.state.value} cell")
    active = [ls for ls in await tx.list_leases() if ls.cell_id == cell.id and ls.state in _ACTIVE_CELL_LEASE_STATES]
    if active and existing.endpoint != cell.endpoint:
        raise s.ConflictError("cell agent endpoint cannot change while leases are active")
    requested: dict[str, float] = {}
    for ls in active:
        wl = await service._require_workload(tx, ls.workload_id)
        mult = 1
        if wl.spec.worker_resource_scope is s.rec.WorkerResourceScope.PER_WORKER:
            mult = existing.worker_count if wl.spec.placement is s.PlacementMode.ELASTIC else wl.spec.worker_count
        for r, qty in s._resource_quantities(ls.resources.per_replica).items():
            requested[r] = requested.get(r, 0) + qty * ls.resources.replicas * mult
    alloc = s._resource_quantities(cell.allocatable)
    if exceeded := sorted(r for r, qty in requested.items() if qty > alloc.get(r, 0)):
        raise s.ConflictError(f"updated cell capacity cannot contain active lease resource {exceeded[0]!r}")
    if cell.max_replica_resources is not None:
        maximum = s._resource_quantities(cell.max_replica_resources)
        for ls in active:
            if oversized := sorted(
                r for r, q in s._resource_quantities(ls.resources.per_replica).items() if q > maximum.get(r, 0)
            ):
                raise s.ConflictError(
                    f"updated per-replica capacity cannot contain active lease resource {oversized[0]!r}"
                )
    if cell.max_gang_replicas is not None:
        if (
            oversized_gang := next((ls for ls in active if ls.resources.replicas > cell.max_gang_replicas), None)
        ) is not None:
            raise s.ConflictError(f"updated replica limit cannot contain active lease {oversized_gang.id!r}")


async def _commit_cell_op(
    service,
    tx,
    principal,
    previous,
    stored,
    action: str,
    *,
    extra=None,
    outbox=_DEFAULT_APPLY_OUTBOX,
    idemp=None,
    owner: s.WorkloadRecord | None = None,
) -> None:
    if outbox is _DEFAULT_APPLY_OUTBOX and owner is None and stored.autoscale_request_workload_id:
        owner = await tx.get_workload(stored.autoscale_request_workload_id)
    await service._require_cell_unreserved(tx, stored.id, owner)
    if outbox is _DEFAULT_APPLY_OUTBOX:
        try:
            await service._require_reviewed_acquisition(tx, stored, owner)
        except (s.ConflictError, s.InputError) as exc:
            raise AcquisitionSupersededError(str(exc)) from exc
    await tx.put_cell(stored)
    if outbox is not None:
        topic, okey, opayload = outbox
        await service._outbox(
            tx,
            topic,
            "cell",
            stored.id,
            okey or f"capacity:{stored.id}:{stored.generation}",
            stored.generation,
            opayload if opayload is not None else s._capacity_apply_payload(stored),
        )
    if idemp is not None:
        await service._record_idempotency(tx, "fleet", *idemp, "cell", stored.id)
    prev_state = None if previous is None else previous.state.value
    payload: s.JsonObject = {"generation": stored.generation, **(extra or {})}
    await service._audit_scoped(
        tx, principal, "cell", stored.id, action, payload, states=(prev_state, stored.state.value)
    )


class CellsMixin:
    """Transactional cells operations."""

    async def _require_reviewed_acquisition(self, tx, cell, owner):
        """A durable apply command is not itself permission to acquire capacity."""
        if not automatic(cell):
            if cell.pool_id and (pool := await tx.get_capacity_pool(cell.pool_id)) and automatic(pool):
                raise s.ConflictError("missing automatic cell ownership")
            if cell.autoscale_request_workload_id is None:
                return  # operator-configured warm floor
            if owner is None or owner.state is not s.WorkloadState.PENDING:
                raise s.ConflictError("autoscale demand is no longer pending")
            if owner.resolved_pool_id is None:
                # Legacy manual placement can still rely on a temporary grant
                # or a reviewed spending limit. Recheck even on RPC retries.
                await self._require_current_placement(tx, owner, [cell])
                return
        if (
            owner is None
            or owner.id != cell.autoscale_request_workload_id
            or owner.state is not s.WorkloadState.PENDING
            or not owner.schedulable
            or owner.preemption_id is not None
            or self.scheduler is None
        ):
            raise s.ConflictError("reviewed capacity requires a pending admitted request")
        await self._require_current_placement(tx, owner, [cell])
        await self._require_automatic_placement(tx, owner, [cell])
        await self._require_cell_empty(tx, cell.id)

        # Remove the proposed cell before replanning. Otherwise it can outrank
        # warm supply and manufacture its own demand. Recheck the exact launch
        # (not just some placement) including grants and shared quota peers.
        snap = await self._load_scheduling_snapshot(tx)
        if owner.id in snap["claimants"]:
            self._require_cold_hold_demand(snap, owner, cell)
            return
        cells = [c for c in snap["cells"] if c.id != cell.id]
        _, _, plans = self._plan_capacity(snap, cells, s.utcnow())
        plan = plans[cell.pool_id]
        if (owner.id, cell.worker_count) not in zip(plan.launch_workload_ids, plan.launch_worker_counts, strict=True):
            raise s.ConflictError("reviewed acquisition is no longer demanded")

    def _require_cold_hold_demand(self, snap, owner, cell):
        """Recheck an already queued cold start, never a substitute or an early lease."""
        ctx = snap["policy_context"]
        calendar = ctx["calendar"]
        claim = calendar.claim(owner)
        if (
            claim is None
            or not claim.best_effort
            or not claim.cold_start_seconds
            or cell.id not in claim.cell_ids
            or any(calendar.held.get(cid) != claim for cid in claim.cell_ids)
        ):
            raise s.ConflictError("reviewed acquisition cannot replace reserved capacity")
        # The normal virtual planner deliberately excludes claimants. Project
        # only their exact held group as ready at window start, with current
        # budgets, quotas and active leases. Never mutate the live calendar.
        window = ReservationCalendar([claim], snap["pools"], max(calendar.now, claim.starts_at), None)
        participants = {owner.id, *(lease.workload_id for lease in snap["leases"])}
        jobs = [w for w in snap["workloads"] if w.id in participants]
        supply = [
            c.model_copy(update={"state": s.CellState.READY})
            if c.id in claim.cell_ids and c.state is s.CellState.REGISTERING
            else c
            for c in snap["cells"]
        ]
        result = self.scheduler.schedule(jobs, supply, leases=snap["leases"], **{**ctx, "calendar": window})
        if not any(
            p.workload_id == owner.id and {ls.cell_id for ls in p.all_leases} == set(claim.cell_ids)
            for p in result.placements
        ):
            raise s.ConflictError("reserved cold start is no longer admissible")

    async def _require_cell_unreserved(
        self, tx: s.RepositorySession, cell_id: str, owner: s.WorkloadRecord | None = None
    ) -> None:
        # All callers hold the concrete cell lock taken by booking. Re-read even
        # when new bookings are disabled or a controller plan saw an idle cell.
        calendar = await self._reservation_calendar(tx)
        if calendar is None:
            return
        if cell_id in calendar.held:
            raise s.ConflictError(f"cell {cell_id!r} is reserved")
        if owner is not None and calendar.claim(owner) is not None:
            raise s.ConflictError("autoscale demand has a reservation")

    async def upsert_cell(
        self, principal: s.Principal, cell: s.CellRecord, *, idempotency_key: str
    ) -> tuple[s.CellRecord, bool]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        key, fp = self._idemp_key_fp(
            idempotency_key, cell.model_copy(update={"created_at": s.datetime.min, "updated_at": s.datetime.min})
        )
        async with self.repository.transaction() as tx:
            if (
                stored := await self._replay_or_none(tx, "fleet", "cell.upsert", key, fp, tx.get_cell, "cell")
            ) is not None:
                return stored, True
            # Match booking's workload -> cell lock order. A stale launch plan
            # must not substitute a different cell, even after a no-show.
            owner_id = cell.autoscale_request_workload_id
            owner = await tx.get_workload(owner_id) if owner_id else None
            existing = await tx.get_cell(cell.id)
            if existing is not None and (automatic(existing) or automatic(cell)):
                raise s.ConflictError("automatic cells cannot be redeclared")
            if (
                existing is not None
                and (existing.billing_started_at is not None or existing.billed_seconds > 0 or existing.idle_seconds > 0)
                and (existing.unit_prices != cell.unit_prices or existing.hourly_cost() != cell.hourly_cost())
            ):
                raise s.ConflictError("cannot change a cell billing rate after billing has started")
            endpoint_changed = existing is not None and existing.endpoint != cell.endpoint
            if existing is not None and existing.state is not s.CellState.DELETED:
                await _validate_live_cell_update(self, tx, existing, cell)
            if existing is not None and endpoint_changed:
                # The replacement agent need not share the old agent's ownership store.
                backend = existing.capacity_backend or (existing.provider if existing.pool_id else "")
                if (
                    capacity_backend_agent_family(backend) in {"gcp", "aws", "azure"}
                    and not s.backend_capabilities(backend).existing_hardware
                ):
                    # Force-delete can retain a previous RELEASED observation. Only
                    # trust the release RPC for this exact deletion generation.
                    releases = await tx.list_outbox_for_aggregates(
                        "cell", {existing.id: existing.generation}, topic="capacity.release"
                    )
                    if existing.state is not s.CellState.DELETED or not any(
                        cmd.state is s.OutboxState.SUCCEEDED for cmd in releases
                    ):
                        raise s.ConflictError("provider release must be confirmed before changing the agent endpoint")
            now = utcnow()
            template_changed = (
                existing is not None
                and existing.pool_id is not None
                and existing.state is s.CellState.REGISTERING
                and existing.provider_phase is None
                and not s.cap_plan.cell_matches_template(existing, cell)
            )
            reprovision = (
                existing is None or existing.state is s.CellState.DELETED or endpoint_changed or template_changed
            )
            upd = {
                "generation": 1 if existing is None else existing.generation + int(reprovision),
                "state": s.CellState.REGISTERING if reprovision else existing.state,
                "created_at": now if existing is None else existing.created_at,
                "availability": cell.availability if existing is None else existing.availability,
                "runtime_process_count": cell.runtime_process_count if reprovision else existing.runtime_process_count,
                "billed_seconds": 0.0 if existing is None else existing.billed_seconds,
                "idle_seconds": 0.0 if existing is None else existing.idle_seconds,
                **{f: (None if reprovision else getattr(existing, f)) for f in _PROVISION_RESET_FIELDS},
                "updated_at": now,
            }
            stored = cell.model_copy(update=upd)
            act = "cell.registered" if existing is None else "cell.updated"
            ob = _DEFAULT_APPLY_OUTBOX if reprovision else None
            await _commit_cell_op(
                self, tx, principal, existing, stored, act, outbox=ob, idemp=("cell.upsert", key, fp), owner=owner
            )
            return stored, False

    async def recreate_cell(
        self, principal: s.Principal, cell_id: str, *, expected_generation: int, idempotency_key: str
    ) -> tuple[s.CellRecord, bool]:
        """Rotate an unavailable unleased cell to a fresh fenced capacity generation."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        key, fp = self._idemp_key_fp(idempotency_key, {"cell_id": cell_id, "expected_generation": expected_generation})
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", "cell.recreate", key, fp)
            cell = s.require_record(await tx.get_cell(cell_id), "cell", cell_id)
            if existing_key is not None:
                return cell, True
            _require_cell_gen(cell, expected_generation, "recreation")
            if cell.state is not s.CellState.UNAVAILABLE:
                raise s.ConflictError(f"cell {cell.id!r} is {cell.state.value}, not unavailable for recreation")
            await self._require_cell_empty(tx, cell.id)
            upd = {
                "state": s.CellState.REGISTERING,
                "generation": cell.generation + 1,
                **dict.fromkeys(_PROVISION_RESET_FIELDS, None),
                "updated_at": utcnow(),
            }
            recreated = cell.model_copy(update=upd)
            await _commit_cell_op(
                self, tx, principal, cell, recreated, "cell.recreation_requested", idemp=("cell.recreate", key, fp)
            )
            return recreated, False

    async def requeue_unprovisioned_cell(
        self, principal: s.Principal, cell_id: str, *, expected_generation: int
    ) -> tuple[s.CellRecord, bool]:
        """Fence and requeue a registering cell that has no live capacity apply command."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            cell = s.require_record(await tx.get_cell(cell_id), "cell", cell_id)
            _require_cell_gen(cell, expected_generation, "provisioning")
            if cell.state is not s.CellState.REGISTERING or cell.provider_phase is not None:
                raise s.ConflictError(f"cell {cell.id!r} is not an unprovisioned registering cell")
            cmds = await tx.list_outbox_for_aggregates("cell", {cell.id: cell.generation}, topic="capacity.apply")
            if any(s._is_active_capacity_apply(cmd, cell) for cmd in cmds):
                return cell, True
            requeued = cell.model_copy(update={"generation": cell.generation + 1, "updated_at": utcnow()})
            await _commit_cell_op(self, tx, principal, cell, requeued, "cell.provisioning_requeued")
            return requeued, False

    async def refence_cell_lifecycle_command(
        self,
        principal: s.Principal,
        cell_id: str,
        *,
        expected_generation: int,
        expected_state: s.CellState,
        idempotency_key: str,
    ) -> tuple[s.CellRecord, bool]:
        """Replace a stale drain or release command with a strictly newer cell fence."""
        if (topic := s._CELL_LIFECYCLE_TOPIC_BY_STATE.get(expected_state)) is None:
            raise s.InputError(f"cell state {expected_state.value!r} has no fenced lifecycle command")
        self._auth(principal, s.Permission.MANAGE_FLEET)
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {"cell_id": cell_id, "expected_generation": expected_generation, "expected_state": expected_state.value},
        )
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", "cell.lifecycle_refence", key, fp)
            cell = s.require_record(await tx.get_cell(cell_id), "cell", cell_id)
            if existing_key is not None:
                return cell, True
            _require_cell_gen(cell, expected_generation, "lifecycle refence")
            if cell.state is not expected_state:
                raise s.ConflictError(
                    f"cell {cell.id!r} is {cell.state.value}, expected {expected_state.value} for lifecycle refence"
                )
            refenced = cell.model_copy(update={"generation": cell.generation + 1, "updated_at": utcnow()})
            ob = (topic, f"{topic}:{refenced.id}:{refenced.generation}", {"cell_id": refenced.id})
            await _commit_cell_op(
                self,
                tx,
                principal,
                cell,
                refenced,
                "cell.lifecycle_refenced",
                extra={"topic": topic},
                outbox=ob,
                idemp=("cell.lifecycle_refence", key, fp),
            )
            return refenced, False

    def _require_capacity_administration(
        self, principal: s.Principal, *, declared_owner: str | None, existing_owner: str | None
    ) -> None:
        if self._allows(principal, s.Permission.MANAGE_FLEET):
            return
        if existing_owner is None and declared_owner is None:
            raise s.AuthorizationError(f"{principal.subject!r} lacks fleet administration for unowned capacity")
        for org_id, failure in (
            (existing_owner, "is owned by another organization"),
            (declared_owner, "would be owned by another organization"),
        ):
            if org_id is None:
                raise s.AuthorizationError(f"{principal.subject!r} cannot move capacity in or out of shared ownership")
            if not self._allows(principal, s.Permission.MANAGE_OWN_CAPACITY, org_id):
                raise s.AuthorizationError(f"{principal.subject!r} cannot administer capacity that {failure}")
