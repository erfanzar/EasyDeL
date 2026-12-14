# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan._internal.correlation import canonical_correlation_id
from eyvan._internal.trace_context import snapshot_trace_parent
from eyvan.server.service._control_plane import shared as s

_SAFE_REJECTION_REASONS = frozenset({"expired", "invalid_capability", "mount_mismatch", "out_of_scope"})
_ACTIVE_EXEC_STATES = frozenset({s.WorkloadState.DISPATCHING, s.WorkloadState.RUNNING, s.WorkloadState.CHECKPOINTING})


class AuditMixin:
    """Transactional audit, progress, secret-mount auth, and outbox operations."""

    async def record_authentication_failure(self, *, route: str, method: str, status_code: int) -> None:
        async with self.repository.transaction() as tx:
            ev = {"route": route[:256], "method": method[:16], "status_code": status_code}
            await self._audit_scoped(
                tx, "anonymous", "authentication", "request", "authentication_failed", ev, prefix="audit"
            )

    async def record_progress_report(
        self,
        *,
        workload_id: str,
        rank: int,
        attempt: int,
        step: int | None = None,
        total: int | None = None,
        message: str = "",
        metrics: s.tp.Mapping[str, float] | None = None,
        now: s.datetime | None = None,
    ) -> s.rec.UserProgressReport:
        moment = now or s.utcnow()
        async with self.repository.transaction() as tx:
            wl = await self._require_workload(tx, workload_id)
            if attempt < wl.attempt:
                existing = await tx.list_progress_reports(workload_id)
                return next(
                    (i for i in existing if i.rank == rank), s.rec.UserProgressReport(rank=rank, attempt=wl.attempt)
                )
            if attempt > wl.attempt:
                raise s.InputError(
                    f"workload {workload_id!r} is at attempt {wl.attempt}; progress cannot name future attempt {attempt}"
                )
            if (topo := await tx.get_workload_topology(workload_id, wl.attempt)) is not None and not topo.contains_rank(
                rank
            ):
                raise s.InputError(
                    f"workload {workload_id!r} attempt {wl.attempt} has ranks "
                    f"0..{topo.total_rank_count - 1}; rank {rank} is outside its frozen topology"
                )
            report = s.rec.UserProgressReport(
                rank=rank,
                attempt=attempt,
                step=step,
                total=total,
                message=message,
                metrics=dict(metrics or {}),
                reported_at=moment,
            )
            await tx.put_progress_report(workload_id, report)
            return report

    async def list_progress_reports(self, principal: s.Principal, workload_id: str) -> list[s.rec.UserProgressReport]:
        async with self.repository.transaction() as tx:
            wl = await self._require_readable_workload(tx, principal, workload_id)
            return [r for r in await tx.list_progress_reports(workload_id) if r.attempt == wl.attempt]

    async def record_artifact_access(
        self, *, org_id: str, project_id: str, workload_id: str, kind: str, object_id: str, action: str, tx=None
    ) -> None:
        async with self._tx_scope(tx) as sess:
            ev = {"workload_id": workload_id, "kind": kind}
            eid = f"{kind}/{object_id}"[:256]
            await self._audit_scoped(
                sess, f"workload:{workload_id}", "artifact", eid, action, ev, scope=(org_id, project_id)
            )
            await self._touch_artifact(sess, org_id=org_id, project_id=project_id, kind=kind, object_id=object_id)

    async def record_secret_issuance(
        self,
        *,
        org_id: str,
        project_id: str,
        workload_id: str,
        attempt: int,
        generation: int,
        dispatch_reservation: s.rec.WorkloadDispatchReservation | None,
        names: tuple[str, ...],
        tx=None,
    ) -> None:
        if names and dispatch_reservation is None:
            raise RuntimeError("secret issuance requires a durable dispatch reservation")
        res = dispatch_reservation
        ev: s.JsonObject = {
            "workload_id": workload_id,
            "attempt": attempt,
            "generation": generation,
            "outbox_id": None if res is None else res.outbox_id,
            "outbox_attempt": None if res is None else res.outbox_attempt,
            "names": list(names),
        }
        async with self._tx_scope(tx) as sess:
            await self._audit_scoped(
                sess, f"workload:{workload_id}", "workload", workload_id, "secret.issued", ev, scope=(org_id, project_id)
            )

    async def secret_redemption_scope(self, workload_id: str) -> tuple[str, str] | None:
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(workload_id)
        return None if wl is None else (wl.org_id, wl.project_id)

    async def record_secret_rejection(self, *, workload_id: str, reason: str, verified_name: str | None = None) -> None:
        safe = reason if reason in _SAFE_REJECTION_REASONS else "invalid_capability"
        async with self.repository.transaction() as tx:
            if (wl := await tx.get_workload(workload_id)) is None:
                return
            ev: s.JsonObject = {
                "workload_id": wl.id,
                "reason": safe,
                **({"name": verified_name} if verified_name is not None else {}),
            }
            await self._audit_scoped(
                tx, f"workload:{wl.id}", "workload", wl.id, "secret.token_rejected", ev, scope=(wl.org_id, wl.project_id)
            )

    async def authorize_secret_mount(
        self,
        *,
        org_id: str,
        project_id: str,
        workload_id: str,
        attempt: int,
        generation: int,
        dispatch_fence: str,
        name: str,
    ) -> tuple[str, str]:
        async with self.repository.transaction() as tx:
            if (wl := await tx.get_workload(workload_id)) is None:
                raise s.AuthorizationError("secret mount is not current for this workload dispatch")
            reference = ""
            allowed_root = None
            granted = False
            res = wl.dispatch_reservation
            lease_ids = self._workload_lease_ids(wl)
            exact_res = res is not None and (
                res.fence,
                res.generation,
                res.workload_attempt,
                res.lease_ids,
                generation,
                attempt,
            ) == (dispatch_fence, wl.generation, wl.attempt, lease_ids, wl.generation, wl.attempt)
            leases = tuple([await tx.get_lease(lid) for lid in lease_ids]) if exact_res else ()
            moment = s.utcnow()
            exact_leases = bool(leases) and all(
                ls is not None and ls.workload_id == wl.id and ls.generation == wl.generation and ls.expires_at > moment
                for ls in leases
            )
            live = False
            if exact_res and exact_leases:
                if wl.state is s.WorkloadState.LEASED:
                    live = await self._dispatch_reservation_may_have_started(tx, wl) and all(
                        ls is not None and ls.state in {s.LeaseState.PENDING, s.LeaseState.QUARANTINED} for ls in leases
                    )
                elif wl.state in _ACTIVE_EXEC_STATES:
                    live = bool(
                        wl.remote_id and all(ls is not None and ls.state is s.LeaseState.ACTIVE for ls in leases)
                    )
            if (
                (wl.org_id, wl.project_id) == (org_id, project_id)
                and live
                and (cand := wl.spec.secret_mounts.get(name, ""))
            ):
                policy = await tx.get_policy(wl.org_id, wl.project_id)
                allowed_root = s.matching_secret_reference_root(
                    cand, () if policy is None else policy.allowed_secret_references
                )
                if allowed_root is not None:
                    reference = cand
                    granted = True
            action = "secret.read" if granted else "secret.read_denied"
            ev: s.JsonObject = {"workload_id": wl.id, "attempt": attempt, "generation": generation, "name": name}
            await self._audit_scoped(
                tx, f"workload:{wl.id}", "workload", wl.id, action, ev, scope=(wl.org_id, wl.project_id)
            )
        if not granted or allowed_root is None:
            raise s.AuthorizationError("secret mount is not current for this workload dispatch")
        return reference, allowed_root

    @staticmethod
    async def _touch_artifact(tx, *, org_id: str, project_id: str, kind: str, object_id: str) -> None:
        try:
            uri = s.art.ManagedArtifactRef(s.art.ManagedArtifactKind(kind), object_id).uri
        except ValueError:
            return
        if (
            rec := await tx.get_managed_artifact(org_id, project_id, uri)
        ) is not None and rec.state is s.ManagedArtifactState.ACTIVE:
            await tx.put_managed_artifact(rec.model_copy(update={"last_accessed_at": s.utcnow()}))

    @staticmethod
    async def _discard_outbox(tx, cmds, reason: str, now: s.datetime) -> None:
        upd = {
            "state": s.OutboxState.DISCARDED,
            "claimed_by": None,
            "claimed_until": None,
            "last_error": reason,
            "updated_at": now,
        }
        for cmd in cmds:
            await tx.put_outbox(cmd.model_copy(update=upd))

    async def _audit_scoped(
        self,
        tx,
        principal,
        entity_type: str,
        entity_id: str,
        action: str,
        payload=None,
        *,
        scope=(None, None),
        states=None,
        prefix="evt",
    ) -> s.AuditEvent:
        prev_state, new_state = states or (None, None)
        ev = s.build_audit_event(
            prefix=prefix,
            actor=principal if isinstance(principal, str) else principal.subject,
            org_id=scope[0],
            project_id=scope[1],
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            previous_state=prev_state,
            new_state=new_state,
            payload=payload,
        )
        return await tx.append_event(ev)

    async def _outbox(
        self,
        tx,
        topic: str,
        aggregate_type: str,
        aggregate_id: str,
        idempotency_key: str,
        generation: int,
        payload: s.JsonObject,
    ) -> s.OutboxRecord:
        record = s.OutboxRecord(
            id=s._new_id("cmd"),
            topic=topic,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            idempotency_key=idempotency_key,
            generation=generation,
            payload=payload,
        )
        if self.correlation_enabled:
            cid = aggregate_id if aggregate_type == "workload" else record.id
            if (
                aggregate_type == "cell"
                and (cell := await tx.get_cell(aggregate_id)) is not None
                and cell.autoscale_request_workload_id
            ):
                cid = cell.autoscale_request_workload_id
            upd = {"correlation_id": canonical_correlation_id(cid), "traceparent": snapshot_trace_parent(enabled=True)}
            record = record.model_copy(update=upd)
        await tx.put_outbox(record)
        return record
