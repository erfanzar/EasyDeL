# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Queue-only priority limits apply to new edits, not previously committed receipts."""

from datetime import UTC, datetime, timedelta

import pytest
from test_governance_auto_reclaim import ADMIN, _tpu_spec

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import InputError

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROPOSAL = {"intra_band_priority": 100, "reason": "deadline"}
FENCE = {"expected_revision": 0, "expected_generation": 1, "idempotency_key": "edit"}


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    return ControlPlaneService(InMemoryRepository())


async def _pending(service, estimate):
    spec = _tpu_spec("job").model_copy(update={"estimated_duration_seconds": estimate})
    job = rec.WorkloadRecord(id="job", org_id="acme", project_id="research", spec=spec, created_by=ADMIN.subject)
    async with service.repository.transaction() as tx:
        await tx.put_workload(job)
    return job


@pytest.mark.parametrize(
    ("band", "seconds"),
    [("debug", 900), ("short", 1800), ("interactive", 3600), ("production", 604800), ("batch", 604800)],
)
async def test_priority_window(service, band, seconds):
    bounded = band not in {"production", "batch"}
    job = await _pending(service, seconds if bounded else seconds + 1)
    end = NOW + timedelta(seconds=seconds)
    proposal = PROPOSAL | {"band": band}
    invalid = [NOW, end + timedelta(microseconds=1)]
    if band != "batch":
        invalid.append(None)
    for expiry in invalid:
        with pytest.raises(InputError):
            await service.preview_priority_change(ADMIN, job.id, **proposal, expires_at=expiry)
        with pytest.raises(InputError):
            await service.reprioritize_workload(ADMIN, job.id, **proposal, **FENCE, expires_at=expiry)
    assert await service.get_workload(ADMIN, job.id) == job
    await service.preview_priority_change(ADMIN, job.id, **proposal, expires_at=end)
    receipt = await service.reprioritize_workload(ADMIN, job.id, **proposal, **FENCE, expires_at=end)
    assert not receipt["replayed"]
    stored = await service.get_workload(ADMIN, job.id)
    assert stored.spec == job.spec and stored.priority_change.expires_at == end


@pytest.mark.parametrize(("band", "estimate"), [("debug", 901), ("short", 1801), ("interactive", 3601)])
async def test_estimate_too_long_even_with_short_expiry(service, band, estimate):
    job = await _pending(service, estimate)
    proposal = PROPOSAL | {"band": band, "expires_at": NOW + timedelta(minutes=1)}
    with pytest.raises(InputError, match="estimate"):
        await service.preview_priority_change(ADMIN, job.id, **proposal)
    with pytest.raises(InputError, match="estimate"):
        await service.reprioritize_workload(ADMIN, job.id, **proposal, **FENCE)
    assert await service.get_workload(ADMIN, job.id) == job


async def test_expiry_checked_after_idempotency_lock(service, monkeypatch):
    job = await _pending(service, 60)
    expiry = NOW + timedelta(seconds=1)
    original = service._idempotent_resource

    async def delayed(*args):
        result = await original(*args)
        monkeypatch.setattr(shared, "utcnow", lambda: expiry)
        return result

    monkeypatch.setattr(service, "_idempotent_resource", delayed)
    with pytest.raises(InputError, match="expiry"):
        await service.reprioritize_workload(ADMIN, job.id, band="interactive", expires_at=expiry, **PROPOSAL, **FENCE)
    assert await service.get_workload(ADMIN, job.id) == job


@pytest.mark.parametrize("band", ["interactive", "production"])
async def test_legacy_unbounded_receipt_replays_without_mutation(service, band):
    job = await _pending(service, 7200)
    request = PROPOSAL | {"band": band, "expires_at": None, "generation": 1, "revision": 1, "actor": ADMIN.subject}
    key, fp = service._idemp_key_fp("edit", {"workload_id": job.id, **request})
    scope = shared._scope(job.org_id, job.project_id)
    async with service.repository.transaction() as tx:
        await service._bind_idempotency(tx, scope, "workload.reprioritize", key, fp, job)
    receipt = await service.reprioritize_workload(ADMIN, job.id, band=band, **PROPOSAL, **FENCE)
    assert receipt["replayed"] and receipt["expires_at"] is None
    assert await service.get_workload(ADMIN, job.id) == job
