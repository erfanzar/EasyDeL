# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.domain.governance import has_approval_gate, reclaim_checkpoint_ready, reclaim_grace
from eyvan.server.service._control_plane import shared as s

_ACTIVE_OUTBOX_STATES = frozenset({s.OutboxState.FAILED, s.OutboxState.PENDING, s.OutboxState.PROCESSING})
_PRIORITY_OP = "workload.reprioritize"
_INTERACTIVE_WINDOWS = {"debug": 15 * 60, "short": 30 * 60, "interactive": 60 * 60}


def _priority_input(
    principal: s.Principal,
    band: str,
    intra_band_priority: int,
    reason: str,
    expires_at: s.datetime | None,
    *,
    generation: int,
    revision: int,
) -> s.rec.QueuePriorityChange:
    if type(generation) is not int or generation < 1 or type(revision) is not int or revision < 0:
        raise s.InputError("expected a positive generation and nonnegative priority revision")
    if expires_at is not None and not isinstance(expires_at, s.datetime):
        raise s.InputError("priority expiry must be a timezone-aware timestamp")
    try:
        return s.rec.QueuePriorityChange.model_validate(
            {
                "generation": generation,
                "revision": revision + 1,
                "actor": principal.subject,
                "reason": reason,
                "band": band,
                "intra_band_priority": intra_band_priority,
                "changed_at": s.utcnow(),
                "expires_at": expires_at,
            }
        )
    except s.ValidationError as exc:
        raise s.InputError("invalid priority band, integer priority, reason or expiry") from exc


def _priority_summary(band: str, priority: int) -> s.JsonObject:
    return {"band": band, "intra_band_priority": priority}


def _key_hash(key: str) -> str:
    return s.hashlib.sha256(key.encode()).hexdigest()[:16]


def _recovery_request(
    subject: str, workload_id: str, expected_generation: int | None, mode: str | None = None
) -> dict[str, str | int]:
    # Keep the original fingerprint for existing unfenced REST requests.
    data: dict[str, str | int] = {"workload_id": workload_id}
    if expected_generation is not None:
        if type(expected_generation) is not int or expected_generation < 1:
            raise s.InputError("expected_generation must be a positive integer")
        data["expected_generation"] = expected_generation
        data["subject"] = subject
    if mode is not None:
        if mode not in ("fresh", "resume"):
            raise s.InputError("mode must be fresh or resume")
        data["mode"] = mode
    return data


async def _load_operated(
    service, tx, principal, workload_id: str, op: str, key: str, fp: str, expected_scope: tuple[str, str] | None = None
):
    wl = await service._require_workload(tx, workload_id)
    service._auth(principal, s.Permission.OPERATE, wl.org_id, wl.project_id)
    if expected_scope is not None and (wl.org_id, wl.project_id) != expected_scope:
        raise s.AuthorizationError("workload is outside the selected project")
    await s.require_unreviewed_workload(tx, wl)
    scope = s._scope(wl.org_id, wl.project_id)
    record = await service._idempotent_resource(tx, scope, op, key, fp)
    if record is not None and record.request_subject not in (None, principal.subject):
        raise s.ConflictError("Idempotency-Key was already used with a different request")
    return wl, scope, record is not None


def _require_nonempty_reason(reason: str, label: str, *, max_len: int | None = None) -> str:
    cleaned = reason.strip()
    if not cleaned:
        raise s.InputError(f"{label} reason must not be empty")
    if max_len is not None and len(cleaned) > max_len:
        raise s.InputError(f"{label} reason must be at most {max_len} characters")
    return cleaned


class WorkloadLifecycleMixin:
    """Transactional workload lifecycle operations."""

    def _authorize_priority_change(self, principal, wl, band: str, expected_scope: tuple[str, str] | None) -> None:
        self._auth(principal, s.Permission.MANAGE_PROJECT, wl.org_id, wl.project_id)
        if expected_scope is not None and (wl.org_id, wl.project_id) != expected_scope:
            raise s.AuthorizationError("workload is outside the selected project")
        if band == "production":
            self._auth(principal, s.Permission.MANAGE_FLEET)

    async def _check_priority_change(
        self, tx, wl: s.WorkloadRecord, change: s.rec.QueuePriorityChange
    ) -> tuple[s.datetime, s.JsonObject]:
        if (
            wl.state is not s.WorkloadState.PENDING
            or not wl.schedulable
            or wl.coordination_kind is not None
            or wl.preemption_id is not None
            or wl.reclaim_deadline_at is not None
            or wl.lease_id is not None
            or wl.training_output is not None
        ):
            raise s.ConflictError("priority edits require an unreserved, schedulable pending workload")
        if change.generation != wl.generation:
            raise s.ConflictError("workload generation changed; refresh the priority preview")
        revision = wl.priority_change.revision if wl.priority_change else 0
        if change.revision != revision + 1:
            raise s.ConflictError("priority revision changed; refresh the priority preview")
        await s.require_unreviewed_workload(tx, wl)
        await self._require_registered_scope(tx, wl.org_id, wl.project_id)
        policy = await tx.get_policy(wl.org_id, wl.project_id)
        ceiling = policy.max_priority if policy else 1000
        if change.intra_band_priority > ceiling:
            raise s.InputError(f"intra-band priority exceeds project maximum {ceiling}")
        # Admission, idempotency and policy reads can block. Stamp only after those waits.
        now = s.utcnow()
        expiry = change.expires_at
        if change.band == "production" and expiry is None:
            raise s.InputError("production requires a priority expiry within seven days")
        if expiry is not None and not now < expiry <= now + s.timedelta(days=7):
            raise s.InputError("priority expiry must be in the next seven days")
        if limit := _INTERACTIVE_WINDOWS.get(change.band):
            if wl.spec.estimated_duration_seconds > limit or expiry is None or expiry > now + s.timedelta(seconds=limit):
                raise s.InputError(f"{change.band} requires an estimate and priority expiry within {limit} seconds")
        active = wl.queue_override(now, ceiling)
        return now, {
            "workload_id": wl.id,
            "state": wl.state.value,
            "generation": wl.generation,
            "revision": revision,
            "current": (
                _priority_summary(active.band, active.intra_band_priority)
                if active
                else _priority_summary(wl.spec.priority_band.value, wl.spec.intra_band_priority)
            ),
            "proposed": _priority_summary(change.band, change.intra_band_priority),
            "expires_at": expiry.isoformat() if expiry else None,
        }

    async def preview_priority_change(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        band: str,
        intra_band_priority: int,
        reason: str,
        expires_at: s.datetime | None = None,
        expected_scope: tuple[str, str] | None = None,
    ) -> s.JsonObject:
        """Preview queue ordering only. Reordering cannot authorize a stop or a new attempt."""
        async with self._read_session() as tx:
            wl = await self._require_workload(tx, workload_id)
            self._authorize_priority_change(principal, wl, band, expected_scope)
            change = _priority_input(
                principal,
                band,
                intra_band_priority,
                reason,
                expires_at,
                generation=wl.generation,
                revision=wl.priority_change.revision if wl.priority_change else 0,
            )
            _, review = await self._check_priority_change(tx, wl, change)
            return review

    async def reprioritize_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        band: str,
        intra_band_priority: int,
        reason: str,
        expected_generation: int,
        expected_revision: int,
        idempotency_key: str,
        expires_at: s.datetime | None = None,
        expected_scope: tuple[str, str] | None = None,
    ) -> s.JsonObject:
        """Serialize edits with lease admission. Rebuild the immutable receipt from the bound request."""
        async with self.repository.transaction() as tx:
            wl = await self._require_workload(tx, workload_id)
            self._authorize_priority_change(principal, wl, band, expected_scope)
            await self._lock_admission_scope(tx, wl.org_id, wl.project_id)
            change = _priority_input(
                principal,
                band,
                intra_band_priority,
                reason,
                expires_at,
                generation=expected_generation,
                revision=expected_revision,
            )
            request = change.model_dump(mode="json", exclude={"changed_at"})
            key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": wl.id, **request})
            scope = s._scope(wl.org_id, wl.project_id)
            replayed = await self._idempotent_resource(tx, scope, _PRIORITY_OP, key, fp) is not None
            if not replayed:
                now, review = await self._check_priority_change(tx, wl, change)
                change = change.model_copy(update={"changed_at": now})
                updated = wl.model_copy(update={"priority_change": change, "updated_at": now})
                await tx.put_workload(updated)
                await self._audit(tx, principal, updated, _PRIORITY_OP, {**request, "previous": review["current"]})
                await self._bind_idempotency(
                    tx, scope, _PRIORITY_OP, key, fp, updated, request_subject=principal.subject
                )
            return {
                "workload_id": wl.id,
                "generation": change.generation,
                "revision": change.revision,
                "status": "applied",
                "replayed": replayed,
                "band": change.band,
                "intra_band_priority": change.intra_band_priority,
                "expires_at": change.expires_at.isoformat() if change.expires_at else None,
            }

    async def cancel_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        idempotency_key: str,
        cascade: bool = True,
        expected_scope: tuple[str, str] | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Request cancellation; pending work cancels synchronously and cascades to descendants by default."""
        key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": workload_id, "cascade": cascade})
        async with self.repository.transaction() as tx:
            wl, scope, replayed = await _load_operated(
                self, tx, principal, workload_id, "workload.cancel", key, fp, expected_scope
            )
            if replayed:
                return wl, True
            if wl.state in {s.WorkloadState.SUCCEEDED, s.WorkloadState.FAILED}:
                raise s.ConflictError(f"cannot cancel a {wl.state.value} workload")
            children = []
            if cascade:
                for child in await s.subjobs_svc.collect_descendants(workload_id, tx.list_child_workloads):
                    if child.state not in s.TERMINAL_WORKLOAD_STATES:
                        await s.require_unreviewed_workload(tx, child)
                        children.append(child)
            updated = await self._cancel_one(tx, principal, wl, "workload.cancel_requested")
            for child in children:
                await self._cancel_one(tx, principal, child, "workload.cancel_cascaded")
            await self._bind_idempotency(
                tx, scope, "workload.cancel", key, fp, updated, request_subject=principal.subject
            )
            return updated, False

    async def _cancel_one(self, tx, principal: s.Principal, workload: s.WorkloadRecord, action: str) -> s.WorkloadRecord:
        if await self._preemption_execution_started(tx, workload):
            raise s.ConflictError("preemption is already executing; retry cancellation after it completes")
        target = s.WorkloadState.CANCELLED if workload.state is s.WorkloadState.PENDING else s.WorkloadState.CANCELLING
        upd = {"preemption_id": None, "reclaim_deadline_at": None, "reclaim_requested_by": None}
        updated = await self._transition_workload(tx, principal, workload, target, action, updates=upd)
        if target is s.WorkloadState.CANCELLING:
            now = s.utcnow()
            for lease in await self._current_leases(tx, updated):
                if lease.revocation_reason == "preemption":
                    await tx.put_lease(lease.model_copy(update={"revocation_reason": None, "updated_at": now}))
            pl = {
                "workload_id": updated.id,
                "lease_id": updated.lease_id,
                "lease_ids": list(updated.lease_ids),
                "remote_id": updated.remote_id,
            }
            await self._outbox(
                tx,
                "workload.cancel",
                "workload",
                updated.id,
                f"cancel:{updated.id}:{updated.generation}",
                updated.generation,
                pl,
            )
        return updated

    @staticmethod
    async def _checkpoint_blocker(tx: s.RepositorySession, wl: s.WorkloadRecord) -> str | None:
        """Check the execution targeted by a fenced request, not just its declared capability."""
        if not reclaim_checkpoint_ready(wl.spec) or not wl.spec.checkpoint_output_uri:
            return "checkpoint requires a single-cell workload with a hook and durable output URI"
        if wl.state is not s.WorkloadState.RUNNING or not wl.remote_id:
            return "checkpoint requires a running remote execution"
        if wl.preemption_id is not None or wl.reclaim_deadline_at is not None:
            return "preemption or reclaim is already in progress"
        lease = await tx.get_lease(wl.lease_id) if wl.lease_id else None
        if (
            lease is None
            or lease.state is not s.LeaseState.ACTIVE
            or lease.expires_at <= s.utcnow()
            or lease.revocation_reason is not None
            or (lease.workload_id, lease.org_id, lease.project_id, lease.generation)
            != (wl.id, wl.org_id, wl.project_id, wl.generation)
        ):
            return "checkpoint requires an active lease for this generation"
        cell = await tx.get_cell(lease.cell_id)
        if cell is None or cell.generation != lease.cell_generation:
            return "checkpoint lease no longer targets the current cell generation"
        return None

    async def checkpoint_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        idempotency_key: str,
        expected_generation: int | None = None,
        expected_scope: tuple[str, str] | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Request an execution-cell checkpoint for a running workload."""
        key, fp = self._idemp_key_fp(
            idempotency_key, _recovery_request(principal.subject, workload_id, expected_generation)
        )
        async with self.repository.transaction() as tx:
            await self._lock_settlement(tx, workload_id)
            wl, scope, replayed = await _load_operated(
                self, tx, principal, workload_id, "workload.checkpoint", key, fp, expected_scope
            )
            if replayed:
                return wl, True
            self._validate_expected_workload(wl, expected_generation, None)
            if not wl.spec.checkpointable:
                raise s.InputError("workload is not checkpointable")
            if wl.spec.cell_group_count > 1:
                raise s.InputError("checkpoint hooks are not supported for multi-cell TPU pod groups")
            if expected_generation is not None and (reason := await self._checkpoint_blocker(tx, wl)):
                raise s.ConflictError(reason)
            updated = await self._transition_workload(
                tx, principal, wl, s.WorkloadState.CHECKPOINTING, "workload.checkpoint_requested"
            )
            pl = {
                "workload_id": updated.id,
                "lease_id": updated.lease_id,
                "remote_id": updated.remote_id,
                "hook": updated.spec.checkpoint_hook,
                "output_uri": updated.spec.checkpoint_output_uri,
            }
            cmd_key = f"checkpoint:{updated.id}:{updated.generation}:{_key_hash(key)}"
            await self._outbox(tx, "workload.checkpoint", "workload", updated.id, cmd_key, updated.generation, pl)
            await self._bind_idempotency(
                tx, scope, "workload.checkpoint", key, fp, updated, request_subject=principal.subject
            )
            return updated, False

    async def reclaim_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        idempotency_key: str,
        reason: str,
        grace_seconds: int | None = None,
        requested_by: str | None = None,
        tx: s.RepositorySession | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Administratively preempt one running workload and requeue it after checkpoint/stop."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        reason = _require_nonempty_reason(reason, "reclaim", max_len=500)
        if grace_seconds is not None and (isinstance(grace_seconds, bool) or grace_seconds < 0):
            raise s.InputError("reclaim grace_seconds must be a non-negative integer")
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {"workload_id": workload_id, "reason": reason, "grace_seconds": grace_seconds, "requested_by": requested_by},
        )
        async with self._tx_scope(tx) as tx:
            await self._lock_settlement(tx, workload_id)
            wl = await self._require_workload(tx, workload_id)
            await s.require_unreviewed_workload(tx, wl)
            scope = s._scope(wl.org_id, wl.project_id)
            if await self._idempotent_resource(tx, scope, "workload.reclaim", key, fp) is not None:
                return wl, True
            if wl.state is not s.WorkloadState.RUNNING:
                raise s.ConflictError(f"only a running workload can be reclaimed; this one is {wl.state.value}")
            if wl.preemption_id is not None:
                raise s.ConflictError("workload is part of a priority preemption; retry after it completes")
            if wl.remote_id is None:
                raise s.ConflictError("running workload has no remote execution to stop")
            if not (leases := await self._current_leases(tx, wl)):
                raise s.ConflictError("running workload holds no lease")
            for ls in leases:
                if (
                    ls.state not in {s.LeaseState.ACTIVE, s.LeaseState.QUARANTINED}
                    or ls.revocation_reason is not None
                    or ls.generation != wl.generation
                ):
                    raise s.ConflictError(f"lease {ls.id!r} is already being revoked")
            spec = wl.spec
            checkpoint = reclaim_checkpoint_ready(spec)
            target = s.WorkloadState.CHECKPOINTING if checkpoint else s.WorkloadState.CANCELLING
            s.ensure_workload_transition(wl.state, target)
            now = s.utcnow()
            eff_grace = grace_seconds if grace_seconds is not None else reclaim_grace(spec, self.default_reclaim_grace_s)
            deadline_at = now + s.timedelta(seconds=eff_grace)
            deadline_iso = deadline_at.isoformat()
            req_trimmed = requested_by.strip() if isinstance(requested_by, str) else ""
            is_gov = bool(req_trimmed or principal.subject.startswith("reclaim:"))
            requester = req_trimmed or principal.subject.removeprefix("reclaim:")
            upd = {
                "state": target,
                "scheduling_reason": f"reclaim requested by {principal.subject}: {reason}",
                "reclaim_deadline_at": deadline_at,
                "reclaim_requested_by": requester,
                "updated_at": now,
            }
            updated = wl.model_copy(update=upd)
            await tx.put_workload(updated)
            for ls in leases:
                st = s.LeaseState.REVOKING if ls.state is s.LeaseState.ACTIVE else ls.state
                await tx.put_lease(
                    ls.model_copy(update={"state": st, "revocation_reason": "preemption", "updated_at": now})
                )
            lease_ids: list[s.JsonValue] = [ls.id for ls in leases]
            cmd_pl: s.JsonObject = {
                "workload_id": updated.id,
                "lease_id": updated.lease_id,
                "lease_ids": lease_ids,
                "lease_states": {ls.id: ls.state.value for ls in leases},
                "remote_id": updated.remote_id,
                "checkpoint": checkpoint,
                "hook": spec.checkpoint_hook if checkpoint else None,
                "output_uri": spec.checkpoint_output_uri if checkpoint else None,
                "grace_period_seconds": spec.checkpoint_grace_seconds,
                "reclaim_grace_seconds": eff_grace,
                "reclaim_deadline_at": deadline_iso,
                "reclaim_deadline_epoch_s": deadline_at.timestamp(),
                "reclaim_policy": spec.reclaim_policy,
                "requested_by": requester,
                "governance_reclaim": is_gov,
                "reason": reason,
                "actor": principal.subject,
            }
            cmd_key = f"reclaim:{updated.id}:{updated.generation}:{_key_hash(key)}"
            cmd = await self._outbox(tx, "workload.reclaim", "workload", updated.id, cmd_key, updated.generation, cmd_pl)
            ev: s.JsonObject = {
                "reason": reason,
                "checkpoint": checkpoint,
                "lease_ids": lease_ids,
                "command_id": cmd.id,
                "grace_seconds": eff_grace,
                "deadline_at": deadline_iso,
                "policy": spec.reclaim_policy,
                "requested_by": requester,
            }
            await self._audit(
                tx,
                principal,
                updated,
                "workload.reclaim_requested",
                ev,
                previous_state=wl.state.value,
                new_state=updated.state.value,
            )
            await self._bind_idempotency(tx, scope, "workload.reclaim", key, fp, updated)
            return updated, False

    @staticmethod
    def _manual_retry_budget_update(wl: s.WorkloadRecord, mode: str | None = None) -> dict[str, int]:
        # Dispatch passes the recorded URI as an environment hint. It cannot require
        # application restore, or omit that hint without discarding the checkpoint.
        if mode == "resume":
            raise s.ConflictError("resume is unsupported: application restore cannot be enforced")
        if mode == "fresh" and wl.checkpoint_uri:
            raise s.ConflictError("fresh retry cannot suppress the recorded checkpoint; submit a new workload")
        if wl.state not in {s.WorkloadState.FAILED, s.WorkloadState.CANCELLED}:
            raise s.ConflictError("only failed or cancelled workloads can be retried")
        if has_approval_gate(wl):
            raise s.ConflictError("workload was never released from approval; resubmit it as a new workload")
        if wl.training_output is not None:
            raise s.ConflictError("A terminal training evaluation requires a new reviewed evaluation, not manual retry")
        failure = ("failure_count", wl.failure_count, wl.spec.max_failure_retries)
        capacity = ("capacity_loss_count", wl.capacity_loss_count, wl.spec.max_retries)
        for field_name, count, limit in (
            (failure, capacity) if wl.state is s.WorkloadState.FAILED else (capacity, failure)
        ):
            if count < limit:
                return {field_name: count + 1}
        raise s.ConflictError("workload retry limit has been exhausted")

    async def retry_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        idempotency_key: str,
        expected_generation: int | None = None,
        expected_scope: tuple[str, str] | None = None,
        mode: str | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Return a failed or cancelled workload to pending with a new generation."""
        key, fp = self._idemp_key_fp(
            idempotency_key, _recovery_request(principal.subject, workload_id, expected_generation, mode)
        )
        plan_id = await self._research_retry_plan_id(principal, workload_id)
        async with self.repository.transaction() as tx:
            plan = s.require_record(await tx.get_research_plan(plan_id), "research plan", plan_id) if plan_id else None
            await self._lock_settlement(tx, workload_id)
            wl, scope, replayed = await _load_operated(
                self, tx, principal, workload_id, "workload.retry", key, fp, expected_scope
            )
            if replayed:
                return wl, True
            self._validate_expected_workload(wl, expected_generation, None)
            budget_update = self._manual_retry_budget_update(wl, mode)
            s.ensure_workload_transition(wl.state, s.WorkloadState.PENDING)
            await self._governance_readmission(tx, wl, f"cannot retry {wl.id}: ")  # type: ignore[attr-defined]
            extra = {
                "attempt": wl.attempt + 1,
                **budget_update,
                "failure_reason": None,
                "reclaim_deadline_at": None,
                "reclaim_requested_by": None,
            }
            updated = self._build_requeued_workload(wl, now=s.utcnow(), extra=extra)
            await self._put_workload_keeping_references(tx, updated)
            if plan is not None:
                await self._reserve_research_retry(tx, plan, updated)
            ev = {"attempt": updated.attempt, "generation": updated.generation}
            await self._audit(
                tx,
                principal,
                updated,
                "workload.retried",
                ev,
                previous_state=wl.state.value,
                new_state=updated.state.value,
            )
            await self._bind_idempotency(
                tx, scope, "workload.retry", key, fp, updated, request_subject=principal.subject
            )
            return updated, False

    async def force_finalize_stuck_workload(
        self,
        principal: s.Principal,
        workload_id: str,
        *,
        reason: str,
        idempotency_key: str,
        now: s.datetime | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Settle a stuck CANCELLING workload, draining unconfirmed cells and reclaiming host-faulted ones."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        reason = _require_nonempty_reason(reason, "force-finalize")
        moment = now or s.utcnow()
        key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": workload_id, "reason": reason})
        async with self.repository.transaction() as tx:
            existing = await self._idempotent_resource(tx, "fleet", "workload.force_finalize", key, fp)
            wl = await self._require_workload(tx, workload_id)
            if existing is not None:
                return wl, True
            if wl.state in s.TERMINAL_WORKLOAD_STATES:
                raise s.ConflictError(f"workload {workload_id!r} is already {wl.state.value}")
            if wl.state is not s.WorkloadState.CANCELLING:
                raise s.ConflictError(
                    f"workload {workload_id!r} is {wl.state.value}; only a stuck cancellation is "
                    "force-finalized, because this gives up the cell rather than returning it"
                )
            cutoff = moment - s.timedelta(seconds=s.STUCK_CANCEL_AFTER_S)
            stuck = [
                c
                for c in await tx.list_outbox_for_aggregates(
                    "workload", {workload_id: wl.generation}, topic="workload.cancel"
                )
                if c.state in _ACTIVE_OUTBOX_STATES and c.created_at <= cutoff
            ]
            if not stuck:
                raise s.ConflictError(
                    f"workload {workload_id!r} has no cancel older than {s.STUCK_CANCEL_AFTER_S:g}s; "
                    "a cancellation still in flight is not stuck"
                )
            await self._discard_outbox(tx, stuck, f"force-finalized: {reason}", moment)
            active = tuple(
                ls for ls in await tx.list_leases(workload_id=workload_id) if ls.state in s.ACTIVE_LEASE_STATES
            )
            await self._settle_workload_leases(tx, principal, wl, active, "force-finalized")
            drained = set()
            reclaimed = set()
            outcomes = []
            for cell_id in sorted({ls.cell_id for ls in active}):
                cell = await tx.get_cell(cell_id)
                if cell is None or cell.state in {s.CellState.DELETED, s.CellState.DELETING}:
                    continue
                if (proof := s._host_fault_proof(cell, wl)) is None:
                    drained.add(cell_id)
                    await tx.put_cell(cell.model_copy(update={"state": s.CellState.DRAINING, "updated_at": moment}))
                    outcomes.append(
                        {
                            "cell_id": cell_id,
                            "outcome": "drained",
                            "reason": "nothing confirmed the process stopped, so the host is given up",
                        }
                    )
                else:
                    reclaimed.add(cell_id)
                    outcomes.append(
                        {
                            "cell_id": cell_id,
                            "outcome": "reclaimed",
                            "reason": f"{proof.diagnosis}, so the process that needed it is gone",
                            "host_fault": proof.code.value,
                            "evidence": proof.evidence,
                        }
                    )
            fail_msg = (
                f"force-finalized after an unconfirmed stop: {reason}"
                if drained or not reclaimed
                else f"force-finalized after a host fault accounted for every cell it held: {reason}"
            )
            upd = {
                "state": s.WorkloadState.CANCELLED,
                "dispatch_reservation": None,
                "failure_reason": fail_msg,
                "updated_at": moment,
            }
            settled = wl.model_copy(update=upd)
            await tx.put_workload(settled)
            await self._release_workload_reservations(tx, principal, wl)
            await self._release_artifact_references(tx, settled, now=moment)
            await self._bind_idempotency(tx, "fleet", "workload.force_finalize", key, fp, settled)
            ev: s.JsonObject = {
                "reason": reason,
                "discarded_commands": sorted(c.id for c in stuck),
                "drained_cells": sorted(drained),
                "reclaimed_cells": sorted(reclaimed),
                "capacity_outcomes": outcomes,
            }
            await self._audit(tx, principal, settled, "workload.force_finalized", ev)
            return settled, False

    async def force_finalize_preemption(
        self, principal: s.Principal, command_id: str, *, reason: str, idempotency_key: str
    ) -> tuple[s.WorkloadRecord, bool]:
        """Attest that every unresolved victim is terminal and retry settlement."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        reason = _require_nonempty_reason(reason, "force-finalize")
        key, fp = self._idemp_key_fp(idempotency_key, {"command_id": command_id, "reason": reason})
        async with self.repository.transaction() as tx:
            existing = await self._idempotent_resource(tx, "fleet", "preemption.force_finalize", key, fp)
            cmd = await tx.get_outbox(command_id)
            if cmd is None or cmd.topic != "workload.preempt":
                raise s.NotFoundError(f"preemption command {command_id!r} was not found")
            target = await self._require_workload(tx, str(cmd.payload["target_workload_id"]))
            if existing is not None:
                return target, True
            if cmd.payload.get("execution_completed"):
                raise s.ConflictError("preemption command is already complete")
            if str(cmd.payload.get("phase")) != "stopping":
                raise s.ConflictError("only a preemption in the stop phase can be force-finalized")
            if not isinstance((victims := cmd.payload.get("victims")), list) or not victims:
                raise s.ConflictError("preemption command has no durable victim set")
            outcomes = {str(k): str(v) for k, v in dict(cmd.payload.get("victim_outcomes") or {}).items()}
            for victim in victims:
                if not isinstance(victim, dict) or "lease_id" not in victim:
                    raise s.ConflictError("preemption command contains an invalid victim")
                outcomes.setdefault(str(victim["lease_id"]), "preempted")
            now = s.utcnow()
            new_pl = {
                **cmd.payload,
                "victim_outcomes": outcomes,
                "stopped_victims": list(outcomes),
                "force_finalize_reason": reason,
                "force_finalize_actor": principal.subject,
            }
            upd = {
                "state": s.OutboxState.FAILED,
                "claimed_by": None,
                "claimed_until": None,
                "available_at": now,
                "last_error": "force-finalize requested",
                "payload": new_pl,
                "updated_at": now,
            }
            await tx.put_outbox(cmd.model_copy(update=upd))
            await self._record_idempotency(tx, "fleet", "preemption.force_finalize", key, fp, "workload", target.id)
            ev = {"reason": reason, "victim_count": len(victims)}
            sc = (target.org_id, target.project_id)
            await self._audit_scoped(
                tx, principal, "preemption", cmd.id, "preemption.force_finalize_requested", ev, scope=sc
            )
            return target, False
