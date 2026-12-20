# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Personal inbox and independently checkpointed relay over the committed audit stream."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from eyvan.records import AlertAcknowledgmentRecord, WorkloadWatchRecord
from eyvan.server.service._control_plane import shared as s

_ACTION = re.compile(r"workload\.[a-z][a-z0-9_.-]{0,80}")
_POSITION = re.compile(r"(watch_[0-9a-f]{32})\.([1-9][0-9]{0,18})\.([0-9a-f]{24})")
_SCAN_LIMIT = 128
_RETRY_LIMIT = 5
_DELIVERY_FAILURE = "Receiver did not confirm delivery"
_WATCH_PAGE = re.compile(r"(watch_[0-9a-f]{32})\.([0-9a-f]{24})")
_STATES = frozenset(state.value for state in s.WorkloadState)
_TERMINAL = frozenset(state.value for state in s.TERMINAL_WORKLOAD_STATES)
_GAP = "Event history gap. Resync with get_workload and create a fresh watch with a new key."


def _position(watch_id: str, event: s.AuditEvent) -> str:
    # SQLite can reuse a sequence after retention. Bind both identities, not just the offset.
    digest = s._fingerprint({"watch": watch_id, "event": event.id})[:24]
    return f"{watch_id}.{event.sequence}.{digest}"


def _parse(position: str) -> tuple[str, int]:
    match = _POSITION.fullmatch(position)
    if not match or (sequence := int(match[2])) > 2**63 - 1:
        raise s.InputError("Invalid alert ID or cursor")
    return match[1], sequence


def _charge_expired_claim(watch: WorkloadWatchRecord, now: s.datetime) -> WorkloadWatchRecord:
    """Under the delivery fence, charge a lost lease once before clearing or replacing it."""
    if watch.delivery_claim is None or watch.delivery_due_at is None or watch.delivery_due_at > now:
        return watch
    attempts = watch.delivery_attempts + 1
    return watch.model_copy(
        update={
            "delivery_attempts": attempts,
            "delivery_claim": None,
            "delivery_error": _DELIVERY_FAILURE,
            "delivery_due_at": watch.delivery_due_at if attempts < _RETRY_LIMIT else None,
        }
    )


def _delivery_status(watch: WorkloadWatchRecord) -> str:
    if watch.stopped_at is not None or watch.expires_at <= s.utcnow():
        return "stopped"
    if watch.destination_id == "inbox":
        return "inbox"
    if watch.delivery_muted:
        return "muted"
    if watch.delivery_due_at is None:
        return "dead_letter"
    if watch.delivery_claim:
        return "sending"
    return "retrying" if watch.delivery_attempts else "ready"


def _receipt(watch: WorkloadWatchRecord, replayed: bool) -> dict[str, object]:
    status = _delivery_status(watch)
    return {
        "watch_id": watch.id,
        "workload_id": watch.workload_id,
        "destination_id": watch.destination_id,
        "event_types": list(watch.event_types),
        "source_sequence": watch.source_sequence,
        "attempt": watch.attempt,
        "expires_at": watch.expires_at.isoformat(),
        "active": status != "stopped",
        "delivery": {
            "status": status,
            "attempts": watch.delivery_attempts,
            "next_attempt_at": watch.delivery_due_at.isoformat() if watch.delivery_due_at else None,
            "last_error": watch.delivery_error,
            "delivered_sequence": watch.delivered_sequence,
        },
        "replayed": replayed,
    }


def _signals(watch: WorkloadWatchRecord, event: s.AuditEvent) -> list[str]:
    """One stable position per source event, even when several subscription filters match."""
    if not _ACTION.fullmatch(event.action):
        return []
    signals = [event.action]
    if event.action == "workload.preemption_started":
        if event.payload.get("additional_lease") is True:
            return []
        if event.new_state == "checkpointing":
            signals.append("workload.checkpoint_requested")
    elif event.action == "workload.reclaim_requested" and event.payload.get("checkpoint") is True:
        signals.append("workload.checkpoint_requested")
    elif event.action == "workload.reclaim_aborted":
        signals.append("workload.checkpoint_failed")
    elif event.action in {"workload.reclaim_checkpointed", "workload.checkpoint_completed"}:
        if event.payload.get("checkpoint_uri") or event.payload.get("checkpoint_recorded") is True:
            signals.append("workload.checkpoint_saved")
    elif event.action in {"workload.reclaimed", "workload.reclaimed_stopped"} or (
        event.action != "workload.preempted" and event.payload.get("provider_preempted") is True
    ):
        signals.append("workload.preempted")
    elif event.previous_state == "dispatching" and event.new_state == "running":
        attempt = event.payload.get("attempt")
        if type(attempt) is int and attempt > 1:
            signals.append("workload.resumed")
    if event.new_state in _TERMINAL and event.previous_state not in _TERMINAL:
        if event.action != "workload.terminal":
            signals.append("workload.terminal")
        if event.payload.get("retries_exhausted") is True:
            signals.append("workload.retries_exhausted")
    return signals if not watch.event_types or any(sig in watch.event_types for sig in signals) else []


async def _workload(tx: s.RepositorySession, scope: tuple[str, str], workload_id: str) -> s.WorkloadRecord:
    wl = await tx.get_workload(workload_id)
    if wl is None or (wl.org_id, wl.project_id) != scope:
        raise s.NotFoundError("Workload not found in this project")
    return wl


async def _owned(
    tx: s.RepositorySession, principal: s.Principal, scope: tuple[str, str], watch_id: str, *, active: bool = True
) -> WorkloadWatchRecord:
    watch = await tx.get_workload_watch(watch_id)
    if not watch or watch.subject != principal.subject or (watch.org_id, watch.project_id) != scope:
        raise s.NotFoundError("Watch not found")
    await _workload(tx, scope, watch.workload_id)
    if active:
        if watch.stopped_at is not None:
            raise s.ConflictError("Watch is stopped")
        if watch.expires_at <= s.utcnow():
            raise s.ConflictError("Watch expired; create a new watch")
    return watch


async def _anchor(tx: s.RepositorySession, watch: WorkloadWatchRecord, position: str | None) -> s.AuditEvent:
    if position is None:
        sequence = watch.source_sequence
    else:
        watch_id, sequence = _parse(position)
        if watch_id != watch.id or sequence < watch.source_sequence:
            raise s.InputError("Invalid cursor for this watch")
    initial = sequence == watch.source_sequence
    rows = await tx.list_events(
        after_sequence=sequence - 1,
        org_id=None if initial else watch.org_id,
        project_id=None if initial else watch.project_id,
        entity_type="workload_watch" if initial else "workload",
        entity_id=watch.id if initial else watch.workload_id,
        limit=1,
    )
    if not rows or rows[0].sequence != sequence or (initial and rows[0].id != watch.source_id):
        raise s.ConflictError(_GAP)
    event = rows[0]
    if position is not None and _position(watch.id, event) != position:
        raise s.ConflictError(_GAP)
    return event


@dataclass(frozen=True)
class WatchDelivery:
    """Short-lived claim. Never serialize the receiver record into user-visible state."""

    watch_id: str
    workload_id: str
    claim_id: str
    receiver: s.rec.WebhookRecord
    alerts: list[dict[str, object]]
    cursor: str
    sequence: int
    expires_at: s.datetime


async def _scan(
    tx: s.RepositorySession, watch: WorkloadWatchRecord, cursor: str | None, limit: int
) -> tuple[list[dict[str, object]], s.AuditEvent, bool]:
    anchor = await _anchor(tx, watch, cursor)
    events = await tx.list_events(
        after_sequence=anchor.sequence,
        org_id=watch.org_id,
        project_id=watch.project_id,
        entity_type="workload",
        entity_id=watch.workload_id,
        limit=_SCAN_LIMIT + 1,
    )
    alerts: list[dict[str, object]] = []
    for event in events[:_SCAN_LIMIT]:
        if signals := _signals(watch, event):
            if len(alerts) == limit:
                return alerts, anchor, True
            attempt = event.payload.get("attempt")
            restore: dict[str, object] = {}
            if event.action == "workload.restore_reported":
                step = event.payload.get("step")
                restore["reported_step"] = step if type(step) is int and 0 <= step < 2**63 else None
                restore["restore_confirmed"] = False
            elif "workload.resumed" in signals:
                restore["restore_confirmed"] = False
            alerts.append(
                {
                    "alert_id": _position(watch.id, event),
                    "sequence": event.sequence,
                    "action": event.action,
                    "signals": signals,
                    # Neither a new attempt nor an application report certifies the restored state.
                    **restore,
                    "timestamp": event.timestamp.isoformat(),
                    "attempt": attempt if type(attempt) is int and 0 <= attempt < 2**63 else None,
                    "state": event.new_state if event.new_state in _STATES else None,
                }
            )
        anchor = event
    return alerts, anchor, len(events) > _SCAN_LIMIT


def _approved(receiver: s.rec.WebhookRecord, subject: str, scope: tuple[str, str]) -> bool:
    return (
        receiver.enabled
        and receiver.watch_subject == subject
        and (receiver.org_id, receiver.project_id) == scope
        and receiver.url.lower().startswith("https://")
        and not receiver.actions
        and not receiver.entity_types
    )


class WatchesMixin:
    """Authorize the requested scope on every call, including replay, then check ownership in the transaction."""

    def _watch_access(self, principal: s.Principal, scope: tuple[str, str], *, write: bool) -> None:
        self._auth(principal, s.Permission.READ, *scope)
        if write:
            self._auth(principal, s.Permission.SUBMIT, *scope)

    async def _watch_operation_target(
        self, tx: s.RepositorySession, principal: s.Principal, org_id: str, project_id: str, key: str
    ) -> dict[str, object] | None:
        """Resolve a normalized key after the caller refreshes grants and authorizes READ in this scope."""
        scope = org_id, project_id
        owner = s.storage_scope(s.storage_scope(*scope), principal.subject)
        receipt = await tx.get_idempotency(owner, "workload.watch", key)
        if receipt is None or receipt.resource_type != "workload_watch" or not receipt.resource_id:
            return None
        try:
            watch = await _owned(tx, principal, scope, receipt.resource_id, active=False)
        except s.NotFoundError:
            return None
        return {"watch_id": watch.id, "workload_id": watch.workload_id}

    async def _watch_receiver(
        self, tx: s.RepositorySession, subject: str, scope: tuple[str, str], destination_id: str
    ) -> tuple[s.rec.WebhookRecord, tuple[s.rec.RoleGrantRecord, ...]]:
        receiver = await tx.get_webhook(destination_id)
        if receiver is None or not _approved(receiver, subject, scope):
            raise s.NotFoundError("Personal destination unavailable")
        # A session or a dev header is not a lasting grant to send data after disconnect.
        user = await tx.get_user(subject)
        if user is None or user.disabled:
            raise s.AuthorizationError("A current team account is required for offline delivery")
        rows = await tx.list_role_grants(subject=subject)
        now = s.utcnow()
        active = tuple(row for row in rows if row.active_at(now))
        actor = s.Principal(subject=subject, grants=tuple(row.grant for row in active))
        self._watch_access(actor, scope, write=True)
        return receiver, active

    def _watch_deadline(
        self, watch: WorkloadWatchRecord, grants: tuple[s.rec.RoleGrantRecord, ...], now: s.datetime
    ) -> s.datetime:
        # Either permission can outlive an individual grant, but delivery requires both.
        lease = min(watch.expires_at, now + s.timedelta(seconds=60))
        scope = watch.org_id, watch.project_id
        until = {s.Permission.READ: now, s.Permission.SUBMIT: now}
        for row in grants:
            actor = s.Principal(subject=watch.subject, grants=(row.grant,))
            for permission in until:
                if self._allows(actor, permission, *scope):
                    until[permission] = max(until[permission], row.expires_at or lease)
        return min(lease, *until.values())

    async def list_watches(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        workload_id: str | None = None,
        cursor: str | None = None,
        limit: int = 20,
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=False)
        if not 1 <= limit <= 20:
            raise s.InputError("limit must be between 1 and 20")

        def position(watch_id: str) -> str:
            digest = s._fingerprint(
                {
                    "subject": principal.subject,
                    "org": org_id,
                    "project": project_id,
                    "workload": workload_id,
                    "id": watch_id,
                }
            )[:24]
            return f"{watch_id}.{digest}"

        after = None
        if cursor is not None:
            match = _WATCH_PAGE.fullmatch(cursor)
            if not match or position(match[1]) != cursor:
                raise s.InputError("Invalid cursor for this watch list")
            after = match[1]
        async with self._read_session() as tx:
            if workload_id is not None:
                await _workload(tx, scope, workload_id)
            watches = await tx.list_personal_watches(
                subject=principal.subject,
                org_id=org_id,
                project_id=project_id,
                workload_id=workload_id,
                now=s.utcnow(),
                after_id=after,
                limit=limit + 1,
            )
            hooks = await tx.list_webhooks(org_id=org_id, project_id=project_id)
            ids = [w.id for w in hooks if _approved(w, principal.subject, scope)]
        page = []
        budget = 11000
        for item in watches[:limit]:
            row = _receipt(item, False)
            budget -= len(json.dumps(row))
            if budget < 0 and page:
                break
            page.append(row)
        return {
            "watches": page,
            "destination_ids": ["inbox", *ids[:32]],
            **({"more_destinations": True} if len(ids) > 32 else {}),
            "next_cursor": position(watches[len(page) - 1].id) if len(watches) > len(page) else None,
        }

    async def watch_workload(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        workload_id: str,
        idempotency_key: str,
        ttl_seconds: int = 604800,
        event_types: tuple[str, ...] = (),
        destination_id: str = "inbox",
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=True)
        if isinstance(ttl_seconds, bool) or not 1 <= ttl_seconds <= 2592000:
            raise s.InputError("ttl_seconds must be between 1 and 2592000")
        if len(event_types) > 32 or any(not _ACTION.fullmatch(action) for action in event_types):
            raise s.InputError("Pass up to 32 workload.* audit action names")
        actions = tuple(sorted(set(event_types)))
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {
                "workload_id": workload_id,
                "event_types": list(actions),
                "ttl_seconds": ttl_seconds,
                "destination_id": destination_id,
            },
        )
        owner = s.storage_scope(s.storage_scope(*scope), principal.subject)
        async with self.repository.transaction() as tx:
            if destination_id != "inbox":
                await self._watch_receiver(tx, principal.subject, scope, destination_id)
            existing = await self._idempotent_resource(tx, owner, "workload.watch", key, fp)
            if existing is not None:
                watch = await _owned(tx, principal, scope, existing.resource_id, active=False)
                return {**_receipt(watch, True), "idempotency_key": key}
            workload = await _workload(tx, scope, workload_id)
            watch_id = s._new_id("watch")
            # Personal interactions belong in the fleet audit, not the shared project feed or its webhooks.
            marker = await self._audit_scoped(tx, principal, "workload_watch", watch_id, "watch.created")
            watch = WorkloadWatchRecord(
                id=watch_id,
                subject=principal.subject,
                org_id=org_id,
                project_id=project_id,
                workload_id=workload_id,
                source_sequence=marker.sequence,
                source_id=marker.id,
                destination_id=destination_id,
                delivery_due_at=marker.timestamp if destination_id != "inbox" else None,
                attempt=workload.attempt,
                event_types=actions,
                expires_at=marker.timestamp + s.timedelta(seconds=ttl_seconds),
            )
            await tx.put_workload_watch(watch)
            await self._record_idempotency(tx, owner, "workload.watch", key, fp, "workload_watch", watch_id)
            return {**_receipt(watch, False), "idempotency_key": key}

    async def list_alerts(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        watch_id: str,
        cursor: str | None = None,
        limit: int = 20,
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=False)
        if not 1 <= limit <= 20:
            raise s.InputError("limit must be between 1 and 20")
        async with self._read_session() as tx:
            watch = await _owned(tx, principal, scope, watch_id)
            alerts, anchor, more = await _scan(tx, watch, cursor, limit)
            for alert in alerts:
                ack = await tx.get_alert_ack(str(alert["alert_id"]))
                alert["acknowledged"] = ack is not None and ack.subject == principal.subject
            resume = _position(watch_id, anchor)
            return {
                "watch_id": watch_id,
                "workload_id": watch.workload_id,
                "alerts": alerts,
                "next_cursor": resume if more else None,
                "resume_cursor": resume,
            }

    async def acknowledge_alert(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        alert_id: str,
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=True)
        watch_id, _ = _parse(alert_id)
        async with self.repository.transaction() as tx:
            watch = await _owned(tx, principal, scope, watch_id)
            event = await _anchor(tx, watch, alert_id)
            if not _signals(watch, event):
                raise s.NotFoundError("Alert not found")
            ack = await tx.get_alert_ack(alert_id)
            if ack is None:
                await tx.put_alert_ack(
                    AlertAcknowledgmentRecord(
                        id=alert_id,
                        subject=principal.subject,
                        watch_id=watch_id,
                        source_sequence=event.sequence,
                    )
                )
                await self._audit_scoped(tx, principal, "workload_watch", watch_id, "watch.acknowledged")
            return {"alert_id": alert_id, "acknowledged": True, "replayed": ack is not None}

    async def unwatch_workload(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        watch_id: str,
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=True)
        async with self.repository.transaction() as tx:
            await tx.get_idempotency("fleet", "watch.delivery", watch_id)
            watch = await _owned(tx, principal, scope, watch_id, active=False)
            if watch.stopped_at is not None:
                return _receipt(watch, True)
            now = s.utcnow()
            stopped = _charge_expired_claim(watch, now).model_copy(
                update={"stopped_at": now, "delivery_due_at": None, "delivery_claim": None}
            )
            await tx.put_workload_watch(stopped)
            await self._audit_scoped(tx, principal, "workload_watch", watch_id, "watch.stopped")
            return _receipt(stopped, False)

    async def set_watch_delivery(
        self, principal: s.Principal, *, org_id: str, project_id: str, watch_id: str, action: str
    ) -> dict[str, object]:
        scope = org_id, project_id
        self._watch_access(principal, scope, write=True)
        if action not in {"mute", "unmute", "retry"}:
            raise s.InputError("Choose mute, unmute or retry")
        async with self.repository.transaction() as tx:
            await tx.get_idempotency("fleet", "watch.delivery", watch_id)
            watch = await _owned(tx, principal, scope, watch_id)
            status = _delivery_status(watch)
            if status == "inbox":
                raise s.ConflictError("This watch has no external delivery")
            if action == "retry" and status != "dead_letter":
                raise s.ConflictError("Only failed deliveries can be retried manually")
            if action == "mute" and status == "dead_letter":
                raise s.ConflictError("Delivery is already paused after failure")
            if (action == "mute" and watch.delivery_muted) or (action == "unmute" and not watch.delivery_muted):
                return _receipt(watch, True)
            if action == "mute":
                watch = _charge_expired_claim(watch, s.utcnow())
            else:
                await self._watch_receiver(tx, principal.subject, scope, watch.destination_id)
                await _anchor(tx, watch, watch.delivery_cursor)
            updated = watch.model_copy(
                update={
                    # Exhaustion pauses delivery as dead-letter, so only retry can rearm it.
                    "delivery_muted": action == "mute" and watch.delivery_attempts < _RETRY_LIMIT,
                    "delivery_claim": None,
                    "delivery_due_at": None if action == "mute" else s.utcnow(),
                    **({"delivery_attempts": 0, "delivery_error": None} if action == "retry" else {}),
                }
            )
            await tx.put_workload_watch(updated)
            await self._audit_scoped(tx, principal, "workload_watch", watch_id, f"watch.{action}")
            return _receipt(updated, False)

    async def claim_watch_delivery(self, principal: s.Principal, watch_id: str) -> WatchDelivery | None:
        """Fence concurrent controllers; never hold a transaction over outbound I/O."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            await tx.get_idempotency("fleet", "watch.delivery", watch_id)
            watch = await tx.get_workload_watch(watch_id)
            now = s.utcnow()
            if (
                watch is None
                or watch.delivery_due_at is None
                or watch.delivery_due_at > now
                or _delivery_status(watch) in {"stopped", "inbox", "muted"}
            ):
                return None
            watch = _charge_expired_claim(watch, now)
            if watch.delivery_due_at is None:
                await tx.put_workload_watch(watch)
                return None
            scope = watch.org_id, watch.project_id
            try:
                receiver, grants = await self._watch_receiver(tx, watch.subject, scope, watch.destination_id)
                await _workload(tx, scope, watch.workload_id)
                alerts, anchor, more = await _scan(tx, watch, watch.delivery_cursor, 20)
                # Scanning can outlast authority even when no alerts matched. Fence cursor advances too.
                now = s.utcnow()
                if watch.expires_at <= now:
                    return None
                expires_at = self._watch_deadline(watch, grants, now)
                if expires_at <= now:
                    raise s.AuthorizationError("Watch delivery authorization expired")
            except (s.AuthorizationError, s.NotFoundError, s.ConflictError) as exc:
                error = _GAP if isinstance(exc, s.ConflictError) else "Access or destination no longer available"
                await tx.put_workload_watch(
                    watch.model_copy(update={"delivery_due_at": None, "delivery_claim": None, "delivery_error": error})
                )
                return None
            cursor = _position(watch.id, anchor)
            if not alerts:
                await tx.put_workload_watch(
                    watch.model_copy(
                        update={
                            "delivery_due_at": now if more else now + s.timedelta(seconds=15),
                            "delivery_cursor": cursor,
                            "delivery_claim": None,
                        }
                    )
                )
                return None
            claim = s._new_id("delivery")
            await tx.put_workload_watch(
                watch.model_copy(update={"delivery_due_at": expires_at, "delivery_claim": claim})
            )
            return WatchDelivery(
                watch.id, watch.workload_id, claim, receiver, alerts, cursor, anchor.sequence, expires_at
            )

    async def finish_watch_delivery(self, principal: s.Principal, delivery: WatchDelivery, *, success: bool) -> bool:
        """Commit only the live claim. A lost response retries the same logical alert IDs."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            await tx.get_idempotency("fleet", "watch.delivery", delivery.watch_id)
            watch = await tx.get_workload_watch(delivery.watch_id)
            now = s.utcnow()
            if (
                watch is None
                or watch.delivery_claim != delivery.claim_id
                or watch.delivery_due_at is None
                or watch.delivery_due_at <= now
                or _delivery_status(watch) != "sending"
            ):
                return False
            attempts = 0 if success else watch.delivery_attempts + 1
            due = now + s.timedelta(seconds=0 if success else 30 * 2 ** (attempts - 1))
            updated = watch.model_copy(
                update={
                    "delivery_claim": None,
                    "delivery_error": None if success else _DELIVERY_FAILURE,
                    "delivery_attempts": attempts,
                    "delivery_due_at": due if attempts < _RETRY_LIMIT else None,
                    "delivery_cursor": delivery.cursor if success else watch.delivery_cursor,
                    "delivered_sequence": delivery.sequence if success else watch.delivered_sequence,
                }
            )
            await tx.put_workload_watch(updated)
            return success
