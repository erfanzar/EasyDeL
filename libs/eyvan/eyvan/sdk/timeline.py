# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ordered workload lifecycle timeline derived from audit events."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import datetime, timedelta

from eyvan.records import AuditEvent

_PHRASES: dict[str, str] = {
    "workload.submitted": "submitted",
    "workload.admitted": "admitted",
    "workload.wave_admitted": "admitted as part of a wave",
    "workload.dag_released": "released by its dependencies",
    "workload.group_released": "released with its group",
    "workload.leased": "leased capacity",
    "workload.dispatch_reserved": "dispatch reserved",
    "workload.dispatch_reservation_failed": "dispatch reservation failed",
    "workload.dispatched": "dispatched to its cells",
    "workload.running": "running",
    "workload.preemption_started": "preempted; checkpointing",
    "workload.checkpoint_completed": "checkpoint written",
    "workload.kicked": "kicked off its host",
    "workload.recovery_queued": "queued to run again",
    "workload.capacity_recovery_queued": "queued again after losing capacity",
    "workload.cancelled_after_loss": "cancelled after losing capacity",
    "workload.lost": "lost",
    "workload.orphaned": "orphaned; its lease was gone",
    "workload.force_finalized": "force finalized by an operator",
    "workload.agent_fence_conflict": "refused by its agent as out of date",
    "workload.batch_settled": "settled with its batch",
    "workload.cancelled": "cancelled",
    "workload.succeeded": "succeeded",
    "workload.failed": "failed",
    "lease.created": "capacity leased",
    "lease.settled": "capacity released",
    "lease.released_unstarted": "capacity released before it started",
}
_DETAIL_KEYS: tuple[str, ...] = (
    "reason",
    "dispatch_elapsed_s",
    "failure_reason",
    "scheduling_reason",
    "diagnostic",
    "detail",
    "cell_id",
    "zone",
    "pool_id",
    "members",
    "attempt",
)
_STATE_IS_THE_STORY = frozenset({"workload.state_changed"})


@dataclass(frozen=True, slots=True)
class Moment:
    """One recorded event with its elapsed offset from the first event."""

    at: datetime
    since_start: timedelta
    headline: str
    detail: str
    state: str | None

    @property
    def elapsed(self) -> str:
        hours, rem = divmod(max(int(self.since_start.total_seconds()), 0), 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}"


def _phrase(event: AuditEvent) -> str:
    if event.action in _STATE_IS_THE_STORY:
        return ""
    return _PHRASES.get(event.action) or event.action.split(".", 1)[-1].replace("_", " ")


def _detail(event: AuditEvent) -> str:
    payload = event.payload if isinstance(event.payload, dict) else {}
    parts: list[str] = []
    for key in _DETAIL_KEYS:
        value = payload.get(key)
        if value in (None, "", []):
            continue
        parts.append(value if isinstance(value, str) else f"{key}={value}")
        if len(parts) == 2:
            break
    return " | ".join(parts)


def timeline(events: tp.Sequence[AuditEvent]) -> tuple[Moment, ...]:
    """Order one workload's recorded events by ledger sequence into a narrative."""

    ordered = sorted(events, key=lambda event: (event.sequence, event.timestamp))
    if not ordered:
        return ()
    start = ordered[0].timestamp
    return tuple(
        Moment(
            at=e.timestamp,
            since_start=e.timestamp - start,
            headline=_phrase(e),
            detail=_detail(e),
            state=e.new_state,
        )
        for e in ordered
    )


def render(moments: tp.Sequence[Moment]) -> tuple[str, ...]:
    """Render a narrative as aligned lines, newest last."""

    if not moments:
        return ("[eyvan] nothing has been recorded about this workload yet.",)
    width = max(len(m.elapsed) for m in moments)
    lines: list[str] = []
    for m in moments:
        headline = m.headline or m.state or "state changed"
        if m.state and m.state != headline:
            headline = f"{headline} ({m.state})"
        suffix = f"  --  {m.detail}" if m.detail else ""
        lines.append(f"  {m.elapsed:>{width}}  {headline}{suffix}")
    return tuple(lines)


__all__ = ("Moment", "render", "timeline")
