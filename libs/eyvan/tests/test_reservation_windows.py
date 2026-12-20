# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure booking, restart and safe gap boundaries; no wall clock or repository."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from eyvan.domain.models import (
    CapacityCell,
    CapacityClass,
    PlacementMode,
    ResourceGang,
    ResourceVector,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain.reservations import ReservationStatus, ReservationWindow, backfill_fits, check_booking

NOW = datetime(2026, 3, 10, 9, tzinfo=UTC)
START = NOW + timedelta(hours=3)
END = START + timedelta(hours=3)
TICK = timedelta(microseconds=1)
TOPOLOGY = (("mesh", "2x2"),)
JOB = WorkloadSpec(
    "train",
    WorkloadIdentity("tenant", "project", "user"),
    (ResourceGang("workers", 2, ResourceVector(tpu=2), TOPOLOGY),),
    cell_group_count=2,
    estimated_duration_seconds=1,
)
A = CapacityCell("a", ResourceVector(tpu=4), CapacityClass.ON_DEMAND, topology=TOPOLOGY, exclusive_workloads=True)
B = replace(A, cell_id="b")
C = replace(A, cell_id="c")
D = replace(A, cell_id="d")


def window() -> ReservationWindow:
    return ReservationWindow(
        reservation_id="r1",
        owner="user",
        workload_id="train",
        pool_id="pool",
        cell_ids=("a", "b"),
        starts_at=START,
        ends_at=END,
        deadline=START + timedelta(minutes=10),
        grace_seconds=300,
    )


def test_serialize_by_rechecking_the_winner_and_protect_every_member() -> None:
    first = window()
    second = replace(first, reservation_id="r2", workload_id="eval", cell_ids=("b", "c"))
    other = replace(JOB, workload_id="eval")
    cells = (A, B, C, D)
    check_booking(first, (), workload=JOB, cells=cells, now=NOW)
    check_booking(second, (), workload=other, cells=cells, now=NOW)
    with pytest.raises(ValueError, match="overlap"):
        check_booking(second, (first,), workload=other, cells=cells, now=NOW)
    check_booking(replace(second, cell_ids=("c", "d")), (first,), workload=other, cells=cells, now=NOW)
    with pytest.raises(ValueError, match="workload"):
        duplicate = replace(first, reservation_id="r3", cell_ids=("c", "d"))
        check_booking(duplicate, (first,), workload=JOB, cells=cells, now=NOW)
    with pytest.raises(ValueError, match="reservation_id"):
        reused = replace(second, reservation_id=first.reservation_id, cell_ids=("c", "d"))
        check_booking(reused, (first,), workload=other, cells=cells, now=NOW)


def test_half_open_booking_includes_cold_lead_time_but_not_end() -> None:
    first = window()
    next_job = replace(JOB, workload_id="next")
    second = replace(
        first,
        reservation_id="r2",
        workload_id="next",
        starts_at=END + timedelta(minutes=5),
        ends_at=END + timedelta(hours=1),
        deadline=END + timedelta(minutes=10),
        cold_start_seconds=300,
        best_effort=True,
    )
    assert second.hold_from == END
    assert second.units == 2
    check_booking(second, (first,), workload=next_job, cells=(A, B), now=NOW)
    with pytest.raises(ValueError, match="overlap"):
        early = replace(second, starts_at=second.starts_at - TICK)
        check_booking(early, (first,), workload=next_job, cells=(A, B), now=NOW)
    with pytest.raises(ValueError, match="lead"):
        check_booking(second, (), workload=next_job, cells=(A, B), now=END + TICK)


@pytest.mark.parametrize(
    "bad",
    [
        replace(B, topology=(("mesh", "1x4"),)),
        replace(B, capacity=ResourceVector(tpu=3)),
        replace(B, max_gang_replicas=1),
        replace(B, worker_count=2),
        replace(B, enabled=False),
        replace(B, exclusive_workloads=False),
        replace(B, chip_sharing=True),
    ],
)
def test_no_partial_or_incompatible_gang_even_with_spare_cell(bad: CapacityCell) -> None:
    with pytest.raises(ValueError, match="b"):
        check_booking(window(), (), workload=JOB, cells=(A, bad, C), now=NOW)


def test_no_silent_replacement_or_elastic_or_partial_placement() -> None:
    with pytest.raises(ValueError, match="b"):
        check_booking(window(), (), workload=JOB, cells=(A, C), now=NOW)
    with pytest.raises(ValueError, match="group"):
        check_booking(replace(window(), cell_ids=("a",)), (), workload=JOB, cells=(A,), now=NOW)
    with pytest.raises(ValueError, match="atomic"):
        check_booking(window(), (), workload=replace(JOB, placement=PlacementMode.ELASTIC), cells=(A, B), now=NOW)
    with pytest.raises(ValueError, match="owner"):
        check_booking(replace(window(), owner="someone-else"), (), workload=JOB, cells=(A, B), now=NOW)


def test_cold_and_interruptible_supply_are_never_implicitly_guaranteed() -> None:
    spot = replace(B, capacity_class=CapacityClass.SPOT)
    with pytest.raises(ValueError, match="best_effort"):
        check_booking(window(), (), workload=JOB, cells=(A, spot), now=NOW)
    check_booking(replace(window(), best_effort=True), (), workload=JOB, cells=(A, spot), now=NOW)
    with pytest.raises(ValueError, match="best_effort"):
        replace(window(), cold_start_seconds=30)
    cold = replace(window(), best_effort=True, cold_start_seconds=30)
    with pytest.raises(ValueError, match="latency"):
        check_booking(cold, (), workload=JOB, cells=(A, replace(B, startup_latency_seconds=31)), now=NOW)


def test_three_hour_window_restart_and_no_show_boundaries() -> None:
    w = replace(window(), cold_start_seconds=60, best_effort=True)
    assert w.status_at(w.hold_from - TICK) is ReservationStatus.BOOKED
    assert w.status_at(w.hold_from) is ReservationStatus.PREPARING
    assert w.status_at(START) is ReservationStatus.READY
    cutoff = START + timedelta(seconds=w.grace_seconds)
    assert w.status_at(cutoff - TICK) is ReservationStatus.READY
    assert w.status_at(cutoff) is ReservationStatus.NO_SHOW
    assert replace(w, deadline=START + TICK).status_at(START + TICK) is ReservationStatus.NO_SHOW
    assert w.status_at(END) is ReservationStatus.NO_SHOW
    restarted = replace(w, status=ReservationStatus.ACTIVE, revision=2)
    assert restarted.status_at(END - TICK) is ReservationStatus.ACTIVE
    assert restarted.status_at(END) is ReservationStatus.EXPIRED
    assert w.revision == 1
    cancelled = replace(w, status=ReservationStatus.CANCELLED, revision=2)
    assert cancelled.status_at(START) is ReservationStatus.CANCELLED
    check_booking(replace(window(), reservation_id="new"), (cancelled,), workload=JOB, cells=(A, B), now=NOW)
    retry = replace(window(), starts_at=cutoff, deadline=cutoff + timedelta(seconds=1), reservation_id="retry")
    check_booking(retry, (w,), workload=JOB, cells=(A, B), now=cutoff)


def test_timestamps_are_utc_and_inputs_fail_closed() -> None:
    w = window()
    with pytest.raises(ValueError, match="UTC"):
        replace(w, starts_at=START.replace(tzinfo=None))
    with pytest.raises(ValueError, match="UTC"):
        w.status_at(NOW.astimezone(timezone(timedelta(hours=1))))
    with pytest.raises(ValueError, match="deadline"):
        replace(w, deadline=END + TICK)
    with pytest.raises(ValueError, match="ends_at"):
        replace(w, ends_at=START)
    with pytest.raises(ValueError, match="revision"):
        replace(w, revision=0)
    with pytest.raises(ValueError, match="cell_ids"):
        replace(w, cell_ids=("a", "a"))
    for invalid in ("ab", ("a", 7)):
        with pytest.raises(ValueError, match="cell_ids"):
            replace(w, cell_ids=invalid)
    with pytest.raises(ValueError, match="grace"):
        replace(w, grace_seconds=-1)


def test_two_safe_short_jobs_and_overrun_before_cold_start() -> None:
    w = replace(window(), cold_start_seconds=600, best_effort=True)
    # Each job needs 80 minutes execution, two minutes boot and three minutes cleanup.
    second = NOW + timedelta(minutes=85)
    limits = {"runtime_limit_seconds": 4800, "cleanup_seconds": 180, "cold_start_seconds": 120}
    assert backfill_fits(NOW, w.hold_from, **limits)
    assert backfill_fits(second, w.hold_from, **limits)
    assert not backfill_fits(second + TICK, w.hold_from, **limits)
    assert not backfill_fits(NOW, w.hold_from, runtime_limit_seconds=10800, cleanup_seconds=1)
    assert not backfill_fits(w.hold_from, w.hold_from, runtime_limit_seconds=1, cleanup_seconds=1)


def test_estimates_and_revocability_are_not_proof_of_release() -> None:
    assert JOB.estimated_duration_seconds == 1 and JOB.revocable
    assert not backfill_fits(NOW, START, cleanup_seconds=60)
    assert backfill_fits(NOW, START, runtime_limit_seconds=10800, reclaim_seconds=10740, cleanup_seconds=60)
    assert not backfill_fits(NOW, START, reclaim_seconds=10741, cleanup_seconds=60)
    assert not backfill_fits(NOW, START, runtime_limit_seconds=10**30, cleanup_seconds=1)
    with pytest.raises(ValueError, match="cleanup"):
        backfill_fits(NOW, START, runtime_limit_seconds=1, cleanup_seconds=-1)
    with pytest.raises(ValueError, match="runtime_limit"):
        backfill_fits(NOW, START, runtime_limit_seconds=0, cleanup_seconds=10)
