# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from uuid import uuid4

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service._control_plane.shared import utcnow
from eyvan.server.service.scheduling import _PERIOD_SECONDS, rolled_budget


class LeaseSettlementMixin:
    """Transactional lease settlement and shared idempotency/audit helpers."""

    async def settle_orphaned_lease(
        self, principal: s.Principal, lease_id: str, *, reason: str, expected_generation: int
    ) -> bool:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            lease = await tx.get_lease(lease_id)
            if lease is None or lease.state not in s.ACTIVE_LEASE_STATES or lease.generation != expected_generation:
                return False
            wl = await tx.get_workload(lease.workload_id)
            if not self._lease_is_orphaned(lease, wl):
                return False
            return (await self._settle_lease(tx, principal, wl, lease, reason=reason))[2]

    @classmethod
    def _lease_is_orphaned(cls, lease: s.LeaseRecord, workload: s.WorkloadRecord | None) -> bool:
        return (
            workload is None
            or workload.state in s.TERMINAL_WORKLOAD_STATES
            or lease.id not in cls._workload_lease_ids(workload)
        )

    async def _settle_lease(self, tx, principal: s.Principal, workload, lease: s.LeaseRecord, *, reason: str):
        scope = s._scope(lease.org_id, lease.project_id)
        sc = (lease.org_id, lease.project_id)
        await tx.get_idempotency(scope, "budget.settle", scope)
        budget = await tx.get_budget(lease.org_id, lease.project_id)
        if lease.settled_at is not None:
            return lease, budget, False
        if lease.state not in {s.LeaseState.RELEASED, s.LeaseState.EXPIRED}:
            try:
                s.ensure_lease_transition(lease.state, s.LeaseState.RELEASED)
            except s.InvalidTransition as exc:
                raise s.ConflictError(str(exc)) from exc
        now = utcnow()
        queued_s, running_s = self._lease_clock(lease, now)
        elapsed_h = (queued_s + running_s) / 3_600
        settled_cost = s.costing.cost_for_hours(lease.hourly_cost, elapsed_h)
        hours = self._accelerator_hours(lease, elapsed_h, workload)
        if budget is not None:
            budget = self._rolled_budget(budget, now)
            if budget.settlement_period_id is None or budget.period_opening_spent is None:
                budget = budget.model_copy(
                    update={"settlement_period_id": uuid4().hex, "period_opening_spent": budget.spent}
                )
        ls_upd = {
            "state": lease.state if lease.state is s.LeaseState.EXPIRED else s.LeaseState.RELEASED,
            "settled_cost": settled_cost,
            "accelerator_hours_settled": hours,
            "settlement_reason": reason,
            "settled_at": now,
            "settlement_budget_period_id": None if budget is None else budget.settlement_period_id,
            "queued_seconds": queued_s,
            "running_seconds": running_s,
            "updated_at": now,
        }
        settled = lease.model_copy(update=ls_upd)
        await tx.put_lease(settled)
        ls_ev = {
            "workload_id": lease.workload_id,
            "reason": reason,
            "settled_cost": settled_cost,
            "accelerator_hours_settled": hours,
        }
        await self._audit_scoped(
            tx,
            principal,
            "lease",
            lease.id,
            "lease.settled",
            ls_ev,
            scope=sc,
            states=(lease.state.value, settled.state.value),
        )
        if budget is None:
            return settled, None, True
        acc_hours = dict(budget.accelerator_hours_spent)
        for accel, qty in hours.items():
            acc_hours[accel] = s._decimal_sum(acc_hours.get(accel, 0), qty)
        spent = s._decimal_sum(budget.spent, settled_cost)
        crossed = budget.thresholds_crossed_by(spent)
        b_upd = {
            "spent": spent,
            "accelerator_hours_spent": acc_hours,
            "alerted_thresholds": tuple(sorted({*budget.alerted_thresholds, *crossed})),
            "revision": budget.revision + 1,
            "updated_by": principal.subject,
            "updated_at": now,
        }
        updated_budget = budget.model_copy(update=b_upd)
        await tx.put_budget(updated_budget)
        for threshold in crossed:
            ev = {
                "threshold": threshold,
                "spent": spent,
                "limit": updated_budget.limit,
                "period": updated_budget.period,
                "hard_limit": updated_budget.hard_limit,
            }
            await self._audit_scoped(tx, principal, "budget", scope, "budget.threshold_crossed", ev, scope=sc)
        if (
            crossed
            and workload is not None
            and (workload.org_id, workload.project_id) == sc
            and workload.id == lease.workload_id
            and workload.generation == lease.generation
        ):
            # One workload notification per settlement; amounts and thresholds stay in the budget audit.
            await self._audit(tx, principal, workload, "workload.budget_threshold_crossed")
        b_ev = {
            "lease_id": lease.id,
            "cost_increment": settled_cost,
            "accelerator_hours_increment": hours,
            "spent": spent,
            "accelerator_hours_spent": acc_hours,
        }
        await self._audit_scoped(tx, principal, "budget", scope, "budget.lease_settled", b_ev, scope=sc)
        return settled, updated_budget, True

    @staticmethod
    def _lease_clock(lease: s.LeaseRecord, settled_at: s.datetime) -> tuple[float, float]:
        held = max((settled_at - lease.created_at).total_seconds(), 0.0)
        if lease.run_started_at is None:
            return held, 0.0
        running = max((settled_at - lease.run_started_at).total_seconds(), 0.0)
        return max(held - running, 0.0), min(running, held)

    @staticmethod
    def _accelerator_hours(lease: s.LeaseRecord, elapsed_hours: float, workload=None) -> dict[str, float]:
        res = lease.resource_hours_reserved
        vals = {"gpu": float(res.gpu), "tpu": float(res.tpu), **res.custom}
        est_h = lease.reserved_cost / lease.hourly_cost if lease.hourly_cost else 0.0
        if not est_h and workload is not None:
            est_h = workload.spec.estimated_duration_seconds / 3_600
        return s.costing.scale(vals, elapsed_hours / est_h) if est_h else {k: v for k, v in vals.items() if v}

    @staticmethod
    def _period_seconds(period: str) -> float | None:
        return _PERIOD_SECONDS.get(period.strip().lower())

    @classmethod
    def _rolled_budget(cls, budget: s.rec.BudgetRecord, now: s.datetime) -> s.rec.BudgetRecord:
        return rolled_budget(budget, now)

    async def _transition_workload(
        self,
        tx,
        principal,
        workload,
        target: s.WorkloadState,
        action: str,
        *,
        updates=None,
        evidence: s.JsonObject | None = None,
    ):
        try:
            s.ensure_workload_transition(workload.state, target)
        except s.InvalidTransition as exc:
            raise s.ConflictError(str(exc)) from exc
        now = utcnow()
        changes: dict[str, s.tp.Any] = {"state": target, "updated_at": now, **(updates or {})}
        if target in s.TERMINAL_WORKLOAD_STATES:
            changes["dispatch_reservation"] = None
        updated = workload.model_copy(update=changes)
        await tx.put_workload(updated)
        if target in s.TERMINAL_WORKLOAD_STATES:
            await self._release_workload_reservations(tx, principal, workload)
            await self._release_artifact_references(tx, updated, now=now)
        if action == "workload.checkpoint_completed":
            evidence = {"checkpoint_recorded": bool(updates and updates.get("checkpoint_uri"))}
        await self._audit(
            tx, principal, updated, action, evidence, previous_state=workload.state.value, new_state=target.value
        )
        return updated

    async def _idempotent_resource(
        self, tx, scope: str, operation: str, key: str, fp: str
    ) -> s.IdempotencyRecord | None:
        existing = await tx.get_idempotency(scope, operation, key)
        if existing is not None and existing.fingerprint != fp:
            raise s.ConflictError("Idempotency-Key was already used with a different request")
        return existing

    async def _replay_or_none(self, tx, scope: str, operation: str, key: str, fp: str, loader, label: str):
        if (rec := await self._idempotent_resource(tx, scope, operation, key, fp)) is None:
            return None
        if (resource := await loader(rec.resource_id)) is None:
            raise s.ConflictError(f"idempotency record points to a missing {label}")
        return resource

    @staticmethod
    async def _record_idempotency(
        tx, scope: str, operation: str, key: str, fp: str, rtype: str, rid: str, *, request_subject: str | None = None
    ) -> None:
        rec = s.IdempotencyRecord(
            scope=scope,
            operation=operation,
            key=key,
            fingerprint=fp,
            resource_type=rtype,
            resource_id=rid,
            request_subject=request_subject,
        )
        await tx.put_idempotency(rec)

    @classmethod
    async def _dispatch_reservation_may_have_started(cls, tx, workload: s.WorkloadRecord) -> bool:
        res = workload.dispatch_reservation
        if res is None or (res.generation, res.workload_attempt, res.lease_ids) != (
            workload.generation,
            workload.attempt,
            cls._workload_lease_ids(workload),
        ):
            return False
        if (cmd := await tx.get_outbox(res.outbox_id)) is None:
            return False
        try:
            persisted = s.rec.WorkloadDispatchReservation.model_validate(cmd.payload.get("dispatch_reservation"))
        except Exception:
            persisted = None
        return bool(
            (cmd.topic, cmd.aggregate_type, cmd.aggregate_id, cmd.generation)
            == ("workload.dispatch", "workload", workload.id, workload.generation)
            and cmd.state in {s.OutboxState.PENDING, s.OutboxState.PROCESSING, s.OutboxState.FAILED}
            and persisted == res
        )

    @staticmethod
    async def _preemption_execution_started(tx, workload: s.WorkloadRecord) -> bool:
        if workload.preemption_id is None or (cmd := await tx.get_outbox(workload.preemption_id)) is None:
            return False
        return bool(
            cmd.topic == "workload.preempt"
            and cmd.state is not s.OutboxState.SUCCEEDED
            and cmd.payload.get("execution_started")
            and not cmd.payload.get("execution_completed")
        )

    async def _bind_idempotency(
        self, tx, scope: str, operation: str, key: str, fp: str, resource, *, request_subject: str | None = None
    ) -> None:
        for cls, rtype, get_id in (
            (s.WorkloadRecord, "workload", lambda r: r.id),
            (s.LeaseRecord, "lease", lambda r: r.id),
            (s.PolicyRecord, "policy", lambda r: s._scope(r.org_id, r.project_id)),
            (s.rec.QuotaRecord, "quota", lambda r: self._quota_id(r.org_id, r.project_id, r.principal_id)),
            (s.fed.BudgetGrantRecord, "budget_grant", lambda r: r.id),
            (s.fed.QuotaGrantRecord, "quota_grant", lambda r: r.id),
            (s.rec.BudgetRecord, "budget", lambda r: s._scope(r.org_id, r.project_id)),
            (s.rec.ProjectRecord, "project", lambda r: s._scope(r.org_id, r.id)),
            (s.rec.OrganizationRecord, "organization", lambda r: r.id),
        ):
            if isinstance(resource, cls):
                await self._record_idempotency(
                    tx, scope, operation, key, fp, rtype, get_id(resource), request_subject=request_subject
                )
                return
        raise TypeError(f"no idempotency binding is defined for {type(resource).__name__}")

    @staticmethod
    def _quota_id(org_id: str, project_id: str | None, principal_id: str | None) -> str:
        payload = s.json.dumps((org_id, project_id, principal_id), ensure_ascii=True, separators=(",", ":")).encode()
        return f"quota_{s.hashlib.sha256(payload).hexdigest()}"

    def _require_quota_admin(self, principal: s.Principal, org_id: str, project_id: str | None) -> None:
        if project_id is not None:
            self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
            return
        if not any(
            g.role == s.rec.Role.FLEET_ADMIN or (g.role == s.rec.Role.ORG_ADMIN and g.org_id == org_id)
            for g in principal.grants
        ):
            raise s.AuthorizationError(f"{principal.subject!r} lacks organization quota administration")

    async def _audit(
        self,
        tx,
        principal: s.Principal,
        workload: s.WorkloadRecord,
        action: str,
        payload=None,
        *,
        previous_state=None,
        new_state=None,
    ) -> s.AuditEvent:
        sc = (workload.org_id, workload.project_id)
        st = (previous_state, new_state)
        if action.startswith("workload."):
            payload = {"attempt": workload.attempt, **(payload or {})}
        return await self._audit_scoped(tx, principal, "workload", workload.id, action, payload, scope=sc, states=st)
