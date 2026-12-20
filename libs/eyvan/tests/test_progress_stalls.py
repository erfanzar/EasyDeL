# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from datetime import UTC, datetime, timedelta

import pytest

from eyvan import records as rec
from eyvan.config import EyvanSettings
from eyvan.server.controller import EyvanController, observation
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.errors import AuthorizationError


def _at(seconds: int) -> datetime:
    return datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)


@pytest.fixture
async def running() -> tuple[InMemoryRepository, rec.WorkloadRecord]:
    repo = InMemoryRepository()
    await repo.open()
    workload = rec.WorkloadRecord(
        id="train",
        org_id="acme",
        project_id="research",
        created_by="alice",
        attempt=1,
        state=rec.WorkloadState.RUNNING,
        spec=rec.WorkloadDefinition(
            name="train",
            execution=rec.CommandExecution(kind="command", command="train"),
            gang=rec.ResourceGang(replicas=2, per_replica=rec.ResourceVector(cpu=1.0)),
        ),
    )
    async with repo.transaction() as tx:
        await tx.put_workload(workload)
    return repo, workload


def _controller(repo: InMemoryRepository, threshold: float = 10) -> EyvanController:
    return EyvanController(repo, ControlPlaneService(repo), settings=EyvanSettings(progress_stall_threshold_s=threshold))


def test_threshold_from_environment(monkeypatch):
    monkeypatch.setenv("EYVAN_PROGRESS_STALL_THRESHOLD_S", "0")
    assert EyvanSettings.from_env().progress_stall_interval_s == 0


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_threshold(value):
    with pytest.raises(ValueError, match="progress_stall_threshold_s"):
        EyvanSettings(progress_stall_threshold_s=value)


@pytest.mark.asyncio
async def test_progress_alert_is_a_controller_only_write(running):
    repo, wl = running
    service = ControlPlaneService(repo)
    await service.record_progress_report(workload_id=wl.id, rank=0, attempt=1, step=42, now=_at(0))
    with pytest.raises(AuthorizationError):
        await service.audit_progress_stall(rec.Principal(subject="alice"), wl.id, attempt=1, threshold_s=1, now=_at(2))
    assert await _controller(repo).observe_progress_stalls_once(now=_at(10)) == 1


@pytest.mark.asyncio
async def test_leader_detects_one_stall_per_advance_across_restarts(running, monkeypatch):
    repo, wl = running
    controller = _controller(repo)
    report = controller.service.record_progress_report
    await report(workload_id=wl.id, rank=0, attempt=1, step=42, now=_at(0))
    await report(workload_id=wl.id, rank=1, attempt=1, step=1, now=_at(6))
    await report(workload_id=wl.id, rank=0, attempt=1, step=42, now=_at(10))
    latest = await report(workload_id=wl.id, rank=1, attempt=1, step=0, now=_at(14))
    assert latest.reported_at == _at(14)
    assert await controller.observe_progress_stalls_once(now=_at(15)) == 0
    assert await _controller(repo, 0).observe_progress_stalls_once(now=_at(16)) == 0
    monkeypatch.setattr(observation, "utcnow", lambda: _at(16))
    phase = next(p for p in controller._leader_phases() if p.name == "progress-stalls")
    assert await phase.run() == 1
    await report(workload_id=wl.id, rank=1, attempt=1, message="alive", now=_at(17))
    await report(workload_id=wl.id, rank=1, attempt=1, step=1, now=_at(18))
    late = await report(workload_id=wl.id, rank=1, attempt=1, step=0, now=_at(8))
    assert late.reported_at == _at(18)
    restarted = _controller(repo)
    assert await restarted.observe_progress_stalls_once(now=_at(30)) == 0
    await report(workload_id=wl.id, rank=0, attempt=1, step=43, now=_at(31))
    assert await restarted.observe_progress_stalls_once(now=_at(40)) == 0
    assert await restarted.observe_progress_stalls_once(now=_at(41)) == 1
    async with repo.transaction() as tx:
        events = await tx.list_events(entity_type="workload", entity_id=wl.id)
    assert [e.action for e in events] == ["workload.progress_stalled"] * 2
    assert [(e.payload["attempt"], e.payload["rank"], e.payload["step"]) for e in events] == [(1, 1, 1), (1, 0, 43)]


@pytest.mark.asyncio
async def test_only_current_unfinished_running_steps_count(running):
    repo, wl = running
    controller = _controller(repo)
    report = controller.service.record_progress_report
    await report(workload_id=wl.id, rank=0, attempt=1, message="alive", now=_at(0))
    assert await controller.observe_progress_stalls_once(now=_at(11)) == 0
    await report(workload_id=wl.id, rank=0, attempt=1, step=4, total=5, now=_at(11))
    await report(workload_id=wl.id, rank=0, attempt=1, step=5, now=_at(12))
    await report(workload_id=wl.id, rank=0, attempt=1, step=3, now=_at(13))
    assert await controller.observe_progress_stalls_once(now=_at(23)) == 0
    async with repo.transaction() as tx:
        await tx.put_progress_report(wl.id, rec.UserProgressReport(rank=1, attempt=1, step=0, reported_at=_at(24)))
    assert await controller.observe_progress_stalls_once(now=_at(34)) == 1
    async with repo.transaction() as tx:
        await tx.put_workload(wl.model_copy(update={"attempt": 2}))
    await report(workload_id=wl.id, rank=1, attempt=1, step=99, now=_at(35))
    assert await controller.observe_progress_stalls_once(now=_at(50)) == 0
    await report(workload_id=wl.id, rank=1, attempt=2, step=0, now=_at(51))
    assert await controller.observe_progress_stalls_once(now=_at(61)) == 1
    await report(workload_id=wl.id, rank=1, attempt=2, step=1, now=_at(62))
    async with repo.transaction() as tx:
        await tx.put_workload(wl.model_copy(update={"attempt": 2, "state": rec.WorkloadState.SUCCEEDED}))
    assert await controller.observe_progress_stalls_once(now=_at(80)) == 0
