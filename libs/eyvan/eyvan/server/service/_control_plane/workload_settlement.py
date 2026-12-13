# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s

_FAILED_REQUEUE_STATES = frozenset(
    {s.WorkloadState.LEASED, s.WorkloadState.DISPATCHING, s.WorkloadState.RUNNING, s.WorkloadState.CHECKPOINTING}
)
_PREEMPT_REQUEUE_STATES = _FAILED_REQUEUE_STATES | {s.WorkloadState.CANCELLING}


def _non_null_updates(remote_id: str | None, checkpoint_uri: str | None, failure_reason: str | None) -> dict[str, str]:
    raw = {"remote_id": remote_id, "checkpoint_uri": checkpoint_uri, "failure_reason": failure_reason}
    return {k: v for k, v in raw.items() if v is not None}


class WorkloadSettlementMixin:
    """Transactional workload settlement operations."""

    def _build_requeued_workload(self, workload, *, now, scheduling_reason=None, extra=None) -> s.WorkloadRecord:
        next_gen = workload.generation + 1
        upd = {
            "state": s.WorkloadState.PENDING,
            "generation": next_gen,
            "spec": self.result_spec_for_generation(workload.spec, workload_id=workload.id, generation=next_gen),
            "lease_id": None,
            "lease_ids": (),
            "dispatch_reservation": None,
            "remote_id": None,
            "service_endpoint": None,
            "autoscale_block_reason": None,
            "queue_admission_denial": None,
            "scheduling_reason": scheduling_reason,
            "updated_at": now,
            **(extra or {}),
        }
        return workload.model_copy(update=upd)

    async def _settle_workload_leases(self, tx, principal, workload, leases, reason: str):
        settled = []
        budget = None
        for ls in leases:
            sl, budget, _ = await self._settle_lease(tx, principal, workload, ls, reason=reason)
            settled.append(sl)
        return settled, budget

    async def _lock_settlement_scope(
        self,
        tx,
        workload_id: str,
        *,
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
        expected_cell_generation: int | None = None,
        expected_cell_state: s.CellState | None = None,
        expected_unavailable_reason: str | None = None,
        expected_cell_id: str | None = None,
        expected_dispatch_command: s.OutboxRecord | None = None,
    ) -> s.WorkloadRecord:
        await self._lock_settlement(tx, workload_id)
        wl = await self._require_workload(tx, workload_id)
        self._validate_expected_workload(wl, expected_generation, expected_lease_id, expected_state)
        if expected_dispatch_command is not None:
            dc = expected_dispatch_command
            cmd = await tx.get_outbox(dc.id)
            if (
                wl.dispatch_reservation is not None
                or cmd is None
                or (cmd.topic, cmd.aggregate_type, cmd.aggregate_id, cmd.generation, cmd.attempts)
                != ("workload.dispatch", "workload", wl.id, wl.generation, dc.attempts)
                or cmd.state is not s.OutboxState.PROCESSING
                or cmd.claimed_by is None
                or cmd.claimed_by != dc.claimed_by
                or cmd.claimed_until is None
                or cmd.claimed_until <= s.utcnow()
                or "dispatch_reservation" in cmd.payload
            ):
                raise s.ConflictError("dispatch refusal no longer owns an unreserved workload and live claim")
        await self._lock_admission_scope(tx, wl.org_id, wl.project_id)
        await self._validate_expected_cell_snapshot(
            tx,
            wl,
            expected_cell_generation,
            expected_cell_state,
            expected_unavailable_reason,
            expected_cell_id,
        )
        return wl

    async def transition_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        target: s.WorkloadState,
        *,
        action: str = "workload.state_changed",
        remote_id: str | None = None,
        checkpoint_uri: str | None = None,
        failure_reason: str | None = None,
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
    ) -> s.WorkloadRecord:
        """Apply a reconciler-observed workload transition with audit history."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            wl = await self._require_workload(tx, workload_id)
            self._validate_expected_workload(wl, expected_generation, expected_lease_id, expected_state)
            upd = _non_null_updates(remote_id, checkpoint_uri, failure_reason)
            return await self._transition_workload(tx, principal, wl, target, action, updates=upd)

    async def settle_terminal_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        target: s.WorkloadState,
        *,
        action: str = "workload.terminal",
        remote_id: str | None = None,
        checkpoint_uri: str | None = None,
        failure_reason: str | None = None,
        settle_without_leases: bool = False,
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
        expected_cell_generation: int | None = None,
        expected_cell_state: s.CellState | None = None,
        expected_unavailable_reason: str | None = None,
        expected_cell_id: str | None = None,
        expected_dispatch_command: s.OutboxRecord | None = None,
    ) -> tuple[s.WorkloadRecord, s.LeaseRecord | None, s.rec.BudgetRecord | None]:
        """Atomically finish a workload and settle its current lease reservation."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if target not in s.TERMINAL_WORKLOAD_STATES:
            raise s.InputError(f"{target.value} is not a terminal workload state")
        async with self.repository.transaction() as tx:
            wl = await self._lock_settlement_scope(
                tx,
                workload_id,
                expected_generation=expected_generation,
                expected_lease_id=expected_lease_id,
                expected_state=expected_state,
                expected_cell_generation=expected_cell_generation,
                expected_cell_state=expected_cell_state,
                expected_unavailable_reason=expected_unavailable_reason,
                expected_cell_id=expected_cell_id,
                expected_dispatch_command=expected_dispatch_command,
            )
            if wl.state is not target:
                upd = _non_null_updates(remote_id, checkpoint_uri, failure_reason)
                wl = await self._transition_workload(tx, principal, wl, target, action, updates=upd)
            try:
                leases = await self._current_leases(tx, wl)
            except s.ConflictError:
                if not settle_without_leases:
                    raise
                leases = ()
            if not leases:
                return wl, None, await tx.get_budget(wl.org_id, wl.project_id)
            settled, budget = await self._settle_workload_leases(tx, principal, wl, leases, target.value)
            return wl, settled[0], budget

    async def _settle_and_requeue(
        self,
        principal,
        workload_id: str,
        mode,
        ckpt,
        reason: str,
        action: str,
        *,
        require_preempt: bool = False,
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
        expected_cell_generation: int | None = None,
        expected_cell_state: s.CellState | None = None,
        expected_unavailable_reason: str | None = None,
        expected_cell_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, s.LeaseRecord | None, s.rec.BudgetRecord | None]:
        allowed, label, counter_field, check_limit = mode
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            wl = await self._lock_settlement_scope(
                tx,
                workload_id,
                expected_generation=expected_generation,
                expected_lease_id=expected_lease_id,
                expected_state=expected_state,
                expected_cell_generation=expected_cell_generation,
                expected_cell_state=expected_cell_state,
                expected_unavailable_reason=expected_unavailable_reason,
                expected_cell_id=expected_cell_id,
            )
            if wl.state is s.WorkloadState.PENDING and wl.lease_id is None:
                return wl, None, await tx.get_budget(wl.org_id, wl.project_id)
            if await self._dispatch_reservation_may_have_started(tx, wl):
                raise s.ConflictError("cannot requeue while a workload dispatch may have started")
            if wl.state not in allowed:
                raise s.ConflictError(f"cannot requeue a {label} {wl.state.value} workload")
            if check_limit and wl.failure_count >= wl.spec.max_failure_retries:
                raise s.ConflictError("workload failure retry limit has been exhausted")
            if not (leases := await self._current_leases(tx, wl)):
                raise s.ConflictError(f"{label} workload does not have a current lease")
            if require_preempt and any(ls.revocation_reason != "preemption" for ls in leases):
                raise s.ConflictError("preemption no longer owns the workload lease")
            settled, budget = await self._settle_workload_leases(tx, principal, wl, leases, label)
            bump = {counter_field: getattr(wl, counter_field) + 1} if counter_field else {}
            extra = {"attempt": wl.attempt + 1, "checkpoint_uri": ckpt, **bump}
            resumed = self._build_requeued_workload(wl, now=s.utcnow(), scheduling_reason=reason, extra=extra)
            await self._put_workload_keeping_references(tx, resumed)
            ev = {"checkpoint_uri": ckpt, "released_lease_ids": [ls.id for ls in settled]}
            await self._audit(
                tx, principal, resumed, action, ev, previous_state=wl.state.value, new_state=resumed.state.value
            )
            return resumed, settled[0], budget

    async def settle_preempted_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        checkpoint_uri: str | None = None,
        scheduling_reason: str = "preempted; waiting to resume",
        action: str = "workload.preempted",
        require_preemption_owner: bool = False,
        provider_preempted: bool = False,
        recycle: bool = False,
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
        expected_cell_generation: int | None = None,
        expected_cell_state: s.CellState | None = None,
        expected_unavailable_reason: str | None = None,
        expected_cell_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, s.LeaseRecord | None, s.rec.BudgetRecord | None]:
        """Atomically settle a preempted lease and requeue its workload."""
        field = None if recycle else ("preemption_count" if provider_preempted else "capacity_loss_count")
        mode = (_PREEMPT_REQUEUE_STATES, "preempted", field, False)
        return await self._settle_and_requeue(
            principal,
            workload_id,
            mode,
            checkpoint_uri,
            scheduling_reason,
            action,
            require_preempt=require_preemption_owner,
            expected_generation=expected_generation,
            expected_lease_id=expected_lease_id,
            expected_state=expected_state,
            expected_cell_generation=expected_cell_generation,
            expected_cell_state=expected_cell_state,
            expected_unavailable_reason=expected_unavailable_reason,
            expected_cell_id=expected_cell_id,
        )

    async def settle_failed_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        checkpoint_uri: str | None = None,
        scheduling_reason: str = "execution failed; waiting to retry",
        action: str = "workload.failure_retry_queued",
        expected_generation: int | None = None,
        expected_lease_id: str | None = None,
        expected_state: s.WorkloadState | None = None,
        expected_cell_generation: int | None = None,
        expected_cell_state: s.CellState | None = None,
        expected_unavailable_reason: str | None = None,
        expected_cell_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, s.LeaseRecord | None, s.rec.BudgetRecord | None]:
        """Atomically settle a failed execution's lease and requeue it under the failure retry budget."""
        mode = (_FAILED_REQUEUE_STATES, "failed", "failure_count", True)
        return await self._settle_and_requeue(
            principal,
            workload_id,
            mode,
            checkpoint_uri,
            scheduling_reason,
            action,
            expected_generation=expected_generation,
            expected_lease_id=expected_lease_id,
            expected_state=expected_state,
            expected_cell_generation=expected_cell_generation,
            expected_cell_state=expected_cell_state,
            expected_unavailable_reason=expected_unavailable_reason,
            expected_cell_id=expected_cell_id,
        )

    async def requeue_unstarted_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        scheduling_reason: str,
        expected_generation: int,
        expected_lease_id: str,
        expected_cell_generation: int,
        expected_cell_state: s.CellState,
        expected_unavailable_reason: str | None,
        expected_cell_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, s.LeaseRecord]:
        """Release an undispatched lease without charging its reservation."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            wl = await self._lock_settlement_scope(
                tx,
                workload_id,
                expected_generation=expected_generation,
                expected_lease_id=expected_lease_id,
                expected_state=s.WorkloadState.LEASED,
                expected_cell_generation=expected_cell_generation,
                expected_cell_state=expected_cell_state,
                expected_unavailable_reason=expected_unavailable_reason,
                expected_cell_id=expected_cell_id,
            )
            if await self._dispatch_reservation_may_have_started(tx, wl):
                raise s.ConflictError("cannot requeue while a workload dispatch may have started")
            if wl.state is not s.WorkloadState.LEASED or wl.remote_id is not None:
                raise s.ConflictError("only an undispatched leased workload can be requeued without settlement")
            leases = await self._current_leases(tx, wl)
            if not leases or any(ls.state not in {s.LeaseState.PENDING, s.LeaseState.QUARANTINED} for ls in leases):
                raise s.ConflictError("undispatched workload does not own a releasable pending lease")
            now = s.utcnow()
            upd = {
                "state": s.LeaseState.RELEASED,
                "settlement_reason": "unstarted",
                "settled_at": now,
                "updated_at": now,
            }
            released = tuple(ls.model_copy(update=upd) for ls in leases)
            resumed = self._build_requeued_workload(wl, now=now, scheduling_reason=scheduling_reason)
            for r in released:
                await tx.put_lease(r)
            await self._put_workload_keeping_references(tx, resumed)
            sc = (wl.org_id, wl.project_id)
            st = (leases[0].state.value, released[0].state.value)
            await self._audit_scoped(
                tx, principal, "lease", leases[0].id, "lease.released_unstarted", scope=sc, states=st
            )
            ev = {"released_lease_ids": [ls.id for ls in released]}
            await self._audit(
                tx,
                principal,
                resumed,
                "workload.dispatch_requeued",
                ev,
                previous_state=wl.state.value,
                new_state=resumed.state.value,
            )
            return resumed, released[0]
