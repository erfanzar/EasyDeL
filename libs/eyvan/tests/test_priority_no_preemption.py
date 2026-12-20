# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A queue override cannot reserve capacity by planning an unauthorized eviction."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from eyvan import records as rec
from eyvan.domain import _fast_scheduler as fast
from eyvan.server.service.scheduling import CoreSchedulingService

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
SCOPE = {"org_id": "org", "project_id": "project"}


def _job(name, units, band=rec.PriorityBand.BATCH):
    return rec.WorkloadRecord(
        id=name,
        created_by="user",
        created_at=NOW,
        spec=rec.WorkloadDefinition(
            name=name,
            execution=rec.CommandExecution(command="true"),
            gang=rec.ResourceGang(replicas=1, per_replica=rec.ResourceVector(cpu=units, memory_gib=units)),
            capacity_class=rec.CapacityClass.SPOT,
            priority_band=band,
        ),
        **SCOPE,
    )


def _schedule(native, *, override=True, quota=False):
    running = _job("running", 2).model_copy(update={"state": rec.WorkloadState.RUNNING})
    large = _job("large", 4, rec.PriorityBand.BATCH if override else rec.PriorityBand.PRODUCTION)
    if override:
        change = rec.QueuePriorityChange(
            revision=1,
            generation=1,
            actor="admin",
            reason="deadline",
            band="production",
            intra_band_priority=100,
            changed_at=NOW,
        )
        large = large.model_copy(update={"priority_change": change})
    waiting = _job("waiting", 2)
    capacity = rec.ResourceVector(cpu=4, memory_gib=4)
    cell = rec.CellRecord(
        id="shared",
        provider="local",
        region="local",
        executor="shared",
        state=rec.CellState.READY,
        capacity=capacity,
        allocatable=capacity,
        capacity_class=rec.CapacityClass.SPOT,
    )
    lease = rec.LeaseRecord(
        id="lease",
        workload_id=running.id,
        cell_id=cell.id,
        state=rec.LeaseState.ACTIVE,
        resources=running.spec.gang,
        fencing_token="fence",
        expires_at=NOW + timedelta(hours=1),
        **SCOPE,
    )
    quotas = [rec.QuotaRecord(**SCOPE, limits=capacity, updated_by="admin")] if quota else []
    return CoreSchedulingService(use_native=native).schedule(
        [running, waiting, large], [cell], leases=[lease], quotas=quotas, now=NOW
    )


@pytest.mark.parametrize("quota", [False, True])
def test_override_leaves_free_capacity_and_quota_for_next_job(quota):
    result = _schedule(False, quota=quota)
    assert result.considered_order == ("large", "waiting")
    assert not result.preemptions
    assert [p.workload_id for p in result.placements] == ["waiting"]
    assert [i.workload_id for i in result.infeasibilities] == ["large"]


def test_ordinary_production_job_still_preempts():
    result = _schedule(False, override=False)
    assert [p.workload_id for p in result.preemptions] == ["large"]
    assert not result.placements


@pytest.mark.parametrize("override", [False, True])
def test_native_preemption_parity(override):
    if not fast.is_eyvancore_available():
        pytest.skip("eyvancore unavailable")
    assert _schedule(True, override=override, quota=True) == _schedule(False, override=override, quota=True)


def test_stale_native_cannot_ignore_preemption_permissions(monkeypatch):
    stale = SimpleNamespace(schedule_snapshot=lambda *args: pytest.fail("stale native invoked"))
    monkeypatch.setattr(fast.importlib, "import_module", lambda name: stale)
    with pytest.warns(RuntimeWarning, match="eyvancore"):
        assert _schedule(None) == _schedule(False)
    with pytest.warns(RuntimeWarning, match="eyvancore"), pytest.raises(RuntimeError, match="use_native=True"):
        _schedule(True)
