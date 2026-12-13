# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.domain.governance import has_approval_gate
from eyvan.server.service._control_plane import shared as s

_ACTIVE_OUTBOX_STATES = frozenset({s.OutboxState.FAILED, s.OutboxState.PENDING, s.OutboxState.PROCESSING})


def _key_hash(key: str) -> str:
    return s.hashlib.sha256(key.encode()).hexdigest()[:16]


async def _load_operated(service, tx, principal, workload_id: str, op: str, key: str, fp: str):
    wl = await service._require_workload(tx, workload_id)
    service._auth(principal, s.Permission.OPERATE, wl.org_id, wl.project_id)
    scope = s._scope(wl.org_id, wl.project_id)
    return wl, scope, await service._idempotent_resource(tx, scope, op, key, fp) is not None


def _require_nonempty_reason(reason: str, label: str, *, max_len: int | None = None) -> str:
    cleaned = reason.strip()
    if not cleaned:
        raise s.InputError(f"{label} reason must not be empty")
    if max_len is not None and len(cleaned) > max_len:
        raise s.InputError(f"{label} reason must be at most {max_len} characters")
    return cleaned


class WorkloadLifecycleMixin:
    """Transactional workload lifecycle operations."""

    async def cancel_workload(
        self, principal: s.Principal, workload_id: str, *, idempotency_key: str, cascade: bool = True
    ) -> tuple[s.WorkloadRecord, bool]:
        """Request cancellation; pending work cancels synchronously and cascades to descendants by default."""
        key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": workload_id, "cascade": cascade})
        async with self.repository.transaction() as tx:
            wl, scope, replayed = await _load_operated(self, tx, principal, workload_id, "workload.cancel", key, fp)
            if replayed:
                return wl, True
            if wl.state in {s.WorkloadState.SUCCEEDED, s.WorkloadState.FAILED}:
                raise s.ConflictError(f"cannot cancel a {wl.state.value} workload")
            updated = await self._cancel_one(tx, principal, wl, "workload.cancel_requested")
            if cascade:
                for child in await s.subjobs_svc.collect_descendants(workload_id, tx.list_child_workloads):
                    if child.state not in s.TERMINAL_WORKLOAD_STATES:
                        await self._cancel_one(tx, principal, child, "workload.cancel_cascaded")
            await self._bind_idempotency(tx, scope, "workload.cancel", key, fp, updated)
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

    async def checkpoint_workload(
        self, principal: s.Principal, workload_id: str, *, idempotency_key: str
    ) -> tuple[s.WorkloadRecord, bool]:
        """Request an execution-cell checkpoint for a running workload."""
        key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": workload_id})
        async with self.repository.transaction() as tx:
            wl, scope, replayed = await _load_operated(self, tx, principal, workload_id, "workload.checkpoint", key, fp)
            if replayed:
                return wl, True
            if not wl.spec.checkpointable:
                raise s.InputError("workload is not checkpointable")
            if wl.spec.cell_group_count > 1:
                raise s.InputError("checkpoint hooks are not supported for multi-cell TPU pod groups")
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
            await self._bind_idempotency(tx, scope, "workload.checkpoint", key, fp, updated)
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
        async with self.repository.transaction() as tx:
            await self._lock_settlement(tx, workload_id)
            wl = await self._require_workload(tx, workload_id)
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
            checkpoint = bool(spec.checkpointable and spec.checkpoint_hook and spec.cell_group_count == 1)
            target = s.WorkloadState.CHECKPOINTING if checkpoint else s.WorkloadState.CANCELLING
            s.ensure_workload_transition(wl.state, target)
            now = s.utcnow()
            default_grace = int(getattr(self, "default_reclaim_grace_s", 600))
            eff_grace = (
                grace_seconds
                if grace_seconds is not None
                else (spec.checkpoint_grace_seconds or (default_grace if default_grace >= 0 else 600))
            )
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
    def _manual_retry_budget_update(wl: s.WorkloadRecord) -> dict[str, int]:
        failure = ("failure_count", wl.failure_count, wl.spec.max_failure_retries)
        capacity = ("capacity_loss_count", wl.capacity_loss_count, wl.spec.max_retries)
        for field_name, count, limit in (
            (failure, capacity) if wl.state is s.WorkloadState.FAILED else (capacity, failure)
        ):
            if count < limit:
                return {field_name: count + 1}
        raise s.ConflictError("workload retry limit has been exhausted")

    async def retry_workload(
        self, principal: s.Principal, workload_id: str, *, idempotency_key: str
    ) -> tuple[s.WorkloadRecord, bool]:
        """Return a failed or cancelled workload to pending with a new generation."""
        key, fp = self._idemp_key_fp(idempotency_key, {"workload_id": workload_id})
        async with self.repository.transaction() as tx:
            wl, scope, replayed = await _load_operated(self, tx, principal, workload_id, "workload.retry", key, fp)
            if replayed:
                return wl, True
            if wl.state not in {s.WorkloadState.FAILED, s.WorkloadState.CANCELLED}:
                raise s.ConflictError("only failed or cancelled workloads can be retried")
            if has_approval_gate(wl):
                raise s.ConflictError("workload was never released from approval; resubmit it as a new workload")
            budget_update = self._manual_retry_budget_update(wl)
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
            await self._bind_idempotency(tx, scope, "workload.retry", key, fp, updated)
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
