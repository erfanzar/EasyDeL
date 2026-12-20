# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Personal watch pages and delivery scheduling across repository backends."""

from datetime import UTC, datetime, timedelta, timezone

from test_artifact_collection_scoped_counters import repository as repository

from eyvan.records import AuditEvent, WorkloadWatchRecord

NOW = datetime(2026, 8, 1, 12, 0, 0, 123456, tzinfo=UTC)
TICK = timedelta(microseconds=1)
OFFSET = timezone(timedelta(hours=5, minutes=30))
SCOPE = {"subject": "alice", "org_id": "acme", "project_id": "research"}


def _watch(number, **overrides):
    return WorkloadWatchRecord(
        id=f"watch_{number:032x}",
        created_at=NOW - timedelta(days=1),
        source_sequence=1,
        source_id="evt_1",
        attempt=0,
        **{**SCOPE, "workload_id": "job1", "expires_at": NOW + timedelta(days=1), **overrides},
    )


async def test_retention_cannot_skip_a_backdated_event_after_a_watch_anchor(repository):
    watch = _watch(1)
    events = []
    async with repository.transaction() as tx:
        timestamps = (NOW - TICK, NOW, (NOW - TICK).astimezone(OFFSET), NOW + TICK)
        for index, timestamp in enumerate(timestamps):
            events.append(
                await tx.append_event(
                    AuditEvent(
                        id=f"evt_{index}",
                        actor="alice",
                        entity_type="workload_watch" if index == 1 else "workload",
                        entity_id=watch.id if index == 1 else watch.workload_id,
                        action="workload.updated",
                        timestamp=timestamp,
                    )
                )
            )

        await tx.put_workload_watch(watch.model_copy(update={"source_sequence": events[1].sequence}))

    async with repository.transaction() as tx:
        assert await tx.prune_events(before=NOW.astimezone(OFFSET)) == 1
        assert await tx.prune_events(before=NOW) == 0
        assert await tx.list_events(after_sequence=events[1].sequence) == events[2:]
        assert await tx.prune_events(before=NOW + TICK, limit=1) == 1
        assert await tx.prune_events(before=NOW + TICK) == 1
        assert await tx.list_events() == events[3:]


async def test_personal_watch_pagination_filters_before_limit(repository):
    first = _watch(6, expires_at=NOW + TICK)
    second = _watch(7, workload_id="job2")
    last = _watch(8)
    async with repository.transaction() as tx:
        for watch in (
            last,
            _watch(1, subject="bob"),
            _watch(2, org_id="other"),
            _watch(3, project_id="other"),
            _watch(4, stopped_at=NOW),
            _watch(5, expires_at=NOW.astimezone(OFFSET)),
            second,
            first,
        ):
            await tx.put_workload_watch(watch)

    async with repository.transaction() as tx:
        assert await tx.list_personal_watches(**SCOPE, now=NOW, limit=2) == [first, second]
        assert await tx.list_personal_watches(**SCOPE, now=NOW, after_id=second.id) == [last]
        assert await tx.list_personal_watches(**SCOPE, now=NOW, after_id=last.id) == []
        assert await tx.list_personal_watches(**SCOPE, now=NOW, workload_id="job1", after_id=first.id) == [last]
        assert await tx.list_personal_watches(**SCOPE, now=NOW.astimezone(OFFSET)) == [first, second, last]
        assert await tx.list_personal_watches(**SCOPE, now=NOW, limit=0) == []
        assert await tx.prune_workload_watches(before=NOW.astimezone(OFFSET)) == 0
        assert await tx.prune_workload_watches(before=NOW + TICK) == 1


async def test_delivery_order_cutoffs_and_reschedule(repository):
    def scheduled(number, when=NOW, **overrides):
        return _watch(number, destination_id="wh_" + "a" * 32, delivery_due_at=when, **overrides)

    first = scheduled(9, NOW - TICK, subject="bob")
    second = scheduled(6, NOW.astimezone(OFFSET))
    third = scheduled(7)
    future = scheduled(4, NOW + TICK)
    async with repository.transaction() as tx:
        for watch in (
            _watch(1),
            scheduled(2, stopped_at=NOW),
            scheduled(3, expires_at=NOW),
            future,
            third,
            second,
            first,
        ):
            await tx.put_workload_watch(watch)
        assert await tx.list_due_watch_deliveries(now=NOW, limit=2) == [first, second]
        assert await tx.list_due_watch_deliveries(now=NOW.astimezone(OFFSET)) == [first, second, third]
        assert await tx.list_due_watch_deliveries(now=NOW, limit=0) == []

    async with repository.transaction() as tx:
        later = first.model_copy(update={"delivery_due_at": NOW + 2 * TICK})
        await tx.put_workload_watch(later)
        await tx.put_workload_watch(second.model_copy(update={"delivery_due_at": None}))
        await tx.put_workload_watch(third.model_copy(update={"stopped_at": NOW}))
        assert await tx.list_due_watch_deliveries(now=NOW) == []

    async with repository.transaction() as tx:
        assert await tx.list_due_watch_deliveries(now=NOW + 2 * TICK) == [future, later]
