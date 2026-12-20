# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bound application claims to a frozen dispatch without certifying the checkpoint contents."""

from __future__ import annotations

from collections.abc import Iterable

from eyvan import records as rec


def _all_restored(values: Iterable[bool | None]) -> bool | None:
    flags = set(values)
    if False in flags:
        return False
    return True if flags == {True} else None


def summarize_restore(
    workload: rec.WorkloadRecord,
    topology: rec.WorkloadAttemptTopology | None,
    reports: Iterable[rec.UserProgressReport],
) -> dict[str, str | int | bool | None]:
    """Aggregate one claim per global rank. Never infer a saved step from training progress."""
    if topology is not None and (topology.workload_id, topology.attempt, topology.generation) != (
        workload.id,
        workload.attempt,
        workload.generation,
    ):
        topology = None
    hints = topology.restore_uri_digests if topology else ()
    total = len(hints) or (topology.total_rank_count if topology else None)
    receipts = {
        r.rank: r.restore
        for r in reports
        if 0 <= r.rank < len(hints)
        and r.attempt == workload.attempt
        and r.restore
        and r.restore.generation == workload.generation
    }
    steps = {item.step for item in receipts.values()}
    if not receipts:
        status = "not_reported"
    elif len(steps) != 1:
        status = "inconsistent"
    elif len(receipts) != total:
        status = "partial"
    else:
        status = "reported"
    complete = status == "reported"
    return {
        "status": status,
        "reported_ranks": len(receipts),
        "total_ranks": total,
        "step": next(iter(steps)) if complete else None,
        "input_state_restored": _all_restored(r.input_state_restored for r in receipts.values()) if complete else None,
        "cache_restored": _all_restored(r.cache_restored for r in receipts.values()) if complete else None,
    }
