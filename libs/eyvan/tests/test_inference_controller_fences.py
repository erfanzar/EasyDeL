# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Race the inference controller's read snapshots against operator and replica changes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from test_inference_controller import T0, _make_env, _mark_workload_serving, _spot_pool

from eyvan import records as rec
from eyvan.domain.inference_telemetry import ReplicaTelemetrySample
from eyvan.server.controller import InferenceTelemetryScrapeResult
from eyvan.server.service.errors import ConflictError, NotFoundError

pytestmark = pytest.mark.fast

_RS = rec.InferenceReplicaState
_DS = rec.InferenceDeploymentState
_REQUESTS = ("running_requests", "waiting_requests")
_OPERATOR = rec.HostInterruptionNotice(
    kind=rec.InterruptionKind.OPERATOR_DRAIN,
    source=rec.InterruptionSource.OPERATOR,
    detected_at=T0,
    notice_window_s=0,
)


async def _fleet(*, reviewed: bool = False):
    controller, service, repo, scraper, events, dep = await _make_env(target_replicas=1, autoscale_enabled=True)
    rep = await service.spawn_inference_replica(dep.id)
    assert rep is not None
    ready = rep.model_copy(
        update={
            "state": _RS.READY,
            "cell_id": "cell-a",
            "endpoint_url": "http://10.0.0.1:8001",
            "telemetry": rec.InferenceReplicaTelemetry(
                observed_at=T0, observed_metrics=(*_REQUESTS, "kv_cache_utilization"), kv_cache_utilization=0.95
            ),
        }
    )
    async with repo.transaction() as tx:
        await tx.put_inference_replica(ready)
        if reviewed:
            dep = dep.model_copy(update={"reviewed_hourly_limit": 10.0})
            await tx.put_inference_deployment(dep)
    return controller, service, repo, scraper, events, dep, ready


@pytest.mark.parametrize("state", [_RS.PROVISIONING, _RS.WARMING, _RS.PREEMPTION_WARN, _RS.READY])
@pytest.mark.parametrize("surge", [False, True])
async def test_reviewed_rotation_retires_old_workers_before_replacement(state: _RS, surge: bool) -> None:
    controller, service, repo, scraper, events, dep, rep = await _fleet(reviewed=True)
    actor = rec.Principal(subject=dep.owner, grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    async with repo.transaction() as tx:
        await tx.put_capacity_pool(_spot_pool().model_copy(update={"unit_prices": {"tpu": 0.1}}))
        overlap = T0 + timedelta(minutes=1) if state is _RS.PREEMPTION_WARN else None
        await tx.put_inference_replica(
            rep.model_copy(update={"state": state, "is_surge": surge, "soft_overlap_until": overlap})
        )
    current, _ = await service.rotate_inference_api_key(actor, dep.id)
    assert await controller.scrape_inference_telemetry_once(now=T0) == 0
    assert scraper.keys == []
    assert await controller.autoscale_inference_deployments_once(now=T0) == 0
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    assert await controller.reconcile_inference_replicas_once(now=T0) == 1
    assert events == [(dep.id, rep.replica_id)]
    async with repo.transaction() as tx:
        (old,) = await tx.list_inference_replicas(dep.id)
    if state in {_RS.READY, _RS.PREEMPTION_WARN}:
        assert old.state is _RS.DRAINING and old.drain_started_at == T0
        assert await controller.reconcile_inference_replicas_once(now=T0) == 0
        assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=1)) == 0
        assert await controller.reconcile_inference_lifecycle_once(now=old.drain_deadline_at) == 1
        await controller.reconcile_inference_lifecycle_once(now=old.drain_deadline_at)
    async with repo.transaction() as tx:
        assert (await tx.get_workload(rep.replica_id)).state is rec.WorkloadState.CANCELLED
    assert await controller.reconcile_inference_replicas_once(now=T0 + timedelta(minutes=3)) == 1
    async with repo.transaction() as tx:
        (new,) = [r for r in await tx.list_inference_replicas(dep.id) if r.state is not _RS.TERMINATED]
        assert new.deployment_revision == current.revision and not new.is_surge


async def test_rotation_disallows_cached_probe_and_replacement_over_live_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, service, repo, scraper, events, dep, rep = await _fleet()
    actor = rec.Principal(subject=dep.owner, grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    limited = await service.update_inference_deployment(
        actor,
        dep.id,
        autoscale_policy=dep.autoscale_policy.model_copy(update={"max_replicas": 1}),
        drain_policy=dep.drain_policy.model_copy(update={"max_surge_replicas": 0}),
    )
    current, _ = await service.rotate_inference_api_key(actor, dep.id)
    monkeypatch.setattr(controller, "_cached_inference_deployments", AsyncMock(return_value=[limited]))
    assert await controller.scrape_inference_telemetry_once(now=T0) == 0
    assert scraper.keys == []
    assert await controller._reconcile_dep_replicas(limited, T0) == 0
    assert events == []
    assert await controller._reconcile_dep_replicas(current, T0) == 1
    assert await controller._reconcile_dep_replicas(current, T0) == 0
    assert await service.spawn_inference_replica(dep.id, expected_deployment=current) is None
    async with repo.transaction() as tx:
        assert len(await tx.list_child_workloads(dep.coordinator_workload_id)) == 1
        assert (await tx.get_inference_replica(rep.replica_id)).state is _RS.DRAINING


async def test_new_request_invalidates_idle_scale_to_zero() -> None:
    _, service, repo, _, _, dep = await _make_env(min_replicas=0, target_replicas=1, autoscale_enabled=True)
    async with repo.transaction() as tx:
        decisions = await tx.list_inference_decisions(dep.id)
    now = (dep.last_request_at or dep.created_at) + timedelta(minutes=10)
    await service.touch_inference_deployment_request(dep.id, now=now)
    decision = await service.commit_inference_decision(
        dep.id,
        expected_deployment=dep,
        desired_replicas=0,
        deployment_state=_DS.SCALED_TO_ZERO,
        kind=rec.InferenceDecisionKind.SCALE_TO_ZERO,
        from_replicas=1,
        to_replicas=0,
        reason="idle before request",
    )
    assert decision is None
    async with repo.transaction() as tx:
        assert await tx.get_inference_deployment(dep.id) == dep.model_copy(update={"last_request_at": now})
        assert await tx.list_inference_decisions(dep.id) == decisions


@pytest.mark.parametrize("action", ["autoscale", "upscale", "downscale", "replace", "retire"])
async def test_newer_operator_edit_wins_over_cached_plan(action: str) -> None:
    controller, _, repo, _, events, dep, rep = await _fleet()
    if action == "upscale":
        dep = dep.model_copy(update={"desired_replicas": 2})
    elif action == "downscale":
        dep = dep.model_copy(update={"state": _DS.PAUSED})
    elif action == "replace":
        rep = rep.model_copy(update={"interruption_notice": _OPERATOR})
    elif action == "retire":
        rep = rep.model_copy(update={"state": _RS.DRAINING, "drain_deadline_at": T0})
    current = dep.model_copy(
        update={"state": _DS.ACTIVE, "desired_replicas": 1, "updated_at": dep.updated_at + timedelta(seconds=1)}
    )
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(current)
        await tx.put_inference_replica(rep)
        decisions = await tx.list_inference_decisions(dep.id)
        workload = await tx.get_workload(rep.replica_id)

    if action == "autoscale":
        count = await controller._autoscale_dep(dep, T0)
    elif action in {"upscale", "downscale"}:
        count = await controller._reconcile_dep_replicas(dep, T0)
    else:
        count = await controller._reconcile_dep_lifecycle(dep, T0)
    assert count == 0
    assert events == []
    async with repo.transaction() as tx:
        assert await tx.get_inference_deployment(dep.id) == current
        assert list(await tx.list_inference_replicas(dep.id)) == [rep]
        assert await tx.get_workload(rep.replica_id) == workload
        assert await tx.list_inference_decisions(dep.id) == decisions


@pytest.mark.parametrize(
    ("action", "turnover"),
    [
        ("cancel", {"state": _RS.READY}),
        ("downscale", {"workload_generation": 2}),
        ("retire", {"endpoint_url": "http://10.0.0.2:8001"}),
        ("replace", {"cell_id": "cell-b"}),
        ("reset", {"state": _RS.DRAINING}),
    ],
)
async def test_replica_turnover_between_snapshot_and_write_is_not_an_action(
    monkeypatch: pytest.MonkeyPatch, action: str, turnover: dict[str, object]
) -> None:
    controller, _, repo, _, events, dep, rep = await _fleet()
    if action in {"downscale", "cancel"}:
        dep = dep.model_copy(update={"state": _DS.PAUSED})
    if action == "cancel":
        rep = rep.model_copy(update={"state": _RS.WARMING})
    elif action == "retire":
        rep = rep.model_copy(update={"state": _RS.DRAINING, "drain_deadline_at": T0})
    elif action == "replace":
        rep = rep.model_copy(update={"interruption_notice": _OPERATOR})
    newer = rep.model_copy(update=turnover)
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(dep)
        await tx.put_inference_replica(rep)
        decisions = await tx.list_inference_decisions(dep.id)
        workload = await tx.get_workload(rep.replica_id)
    read = controller._read_session

    @asynccontextmanager
    async def raced_read():
        async with read() as tx:
            yield tx
        monkeypatch.setattr(controller, "_read_session", read)
        async with repo.transaction() as tx:
            await tx.put_inference_replica(newer)

    monkeypatch.setattr(controller, "_read_session", raced_read)
    if action == "reset":
        count = await controller._observe_dep_interruptions(dep, T0)
    elif action in {"downscale", "cancel"}:
        count = await controller._reconcile_dep_replicas(dep, T0)
    else:
        count = await controller._reconcile_dep_lifecycle(dep, T0)
    assert count == 0
    assert events == []
    async with repo.transaction() as tx:
        assert list(await tx.list_inference_replicas(dep.id)) == [newer]
        assert await tx.get_workload(rep.replica_id) == workload
        assert await tx.list_inference_decisions(dep.id) == decisions


@pytest.mark.parametrize(
    "reading",
    [
        {},
        {"observed_at": None},
        {"observed_at": T0},  # Before admission stopped, even though still fresh.
        {"observed_at": T0 + timedelta(seconds=2)},  # Post-drain but stale.
        {"observed_at": T0 + timedelta(seconds=75)},  # Future.
        {"observed_metrics": ()},
        {"observed_metrics": ("running_requests",)},
        {"running_requests": 1},
        {"waiting_requests": 1},
        {"last_probe_error": "unreachable"},
        {"consecutive_health_failures": 1},
    ],
)
async def test_reviewed_operator_drain_requires_post_drain_explicit_idle_or_timeout(
    monkeypatch: pytest.MonkeyPatch, reading: dict[str, object]
) -> None:
    controller, service, repo, _, events, dep, rep = await _fleet(reviewed=True)
    spawn = AsyncMock(return_value=None)
    monkeypatch.setattr(service, "spawn_inference_replica", spawn)
    await service.record_replica_interruption(replica_id=rep.replica_id, notice=_OPERATOR)
    start = T0 + timedelta(seconds=1)
    deadline = start + timedelta(seconds=dep.drain_policy.drain_timeout_s)
    assert await controller.reconcile_inference_lifecycle_once(now=start) == 1
    spawn.assert_not_awaited()
    assert events == [(dep.id, rep.replica_id)]
    async with repo.transaction() as tx:
        draining = await tx.get_inference_replica(rep.replica_id)
        assert draining is not None and draining.state is _RS.DRAINING
        assert draining.drain_started_at == start and draining.drain_deadline_at == deadline
        workload = await tx.get_workload(rep.replica_id)
    now = T0 + timedelta(seconds=5 if reading.get("observed_at") == T0 else 70)
    assert await controller.reconcile_inference_replicas_once(now=now) == 0
    spawn.assert_not_awaited()  # A retiring replica still occupies a reviewed slot.
    tel = rec.InferenceReplicaTelemetry(observed_at=now, observed_metrics=_REQUESTS).model_copy(update=reading)
    await service.apply_inference_replica_update(rep.replica_id, telemetry=tel)
    if reading:
        assert await controller.reconcile_inference_lifecycle_once(now=now) == 0
        async with repo.transaction() as tx:
            assert await tx.get_workload(rep.replica_id) == workload
        now = deadline
    assert await controller.reconcile_inference_lifecycle_once(now=now) == 1
    async with repo.transaction() as tx:
        retired = await tx.get_inference_replica(rep.replica_id)
        assert retired is not None and retired.state is _RS.REPLACING
        assert await tx.get_workload(rep.replica_id) != workload


@pytest.mark.parametrize("state", [_DS.SCALED_TO_ZERO, _DS.PAUSED])
async def test_reviewed_drain_keeps_authenticated_scraping(state: _DS) -> None:
    controller, service, repo, scraper, _, dep, rep = await _fleet(reviewed=True)
    key = await service.open_inference_deployment_key_internal(dep.id)
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(dep.model_copy(update={"state": state, "desired_replicas": 0}))
    if state is _DS.PAUSED:
        with pytest.raises(NotFoundError):
            await service.open_inference_deployment_key_internal(dep.id)
    assert await controller.reconcile_inference_replicas_once(now=T0) == 1
    assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=1)) == 0
    scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
        ok=True, sample=ReplicaTelemetrySample(observed_at=T0, observed_metrics=frozenset(_REQUESTS))
    )
    assert await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=1)) == 1
    assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=2)) == 0
    scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
        ok=True, sample=ReplicaTelemetrySample(observed_metrics=frozenset(_REQUESTS))
    )
    assert await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=2)) == 1
    assert scraper.keys == [key, key]
    assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=3)) == 1


async def test_failed_key_open_skips_probe_and_preserves_drain() -> None:
    controller, _, repo, scraper, _, dep, rep = await _fleet(reviewed=True)
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(dep.model_copy(update={"state": _DS.PAUSED, "api_key_sealed": "invalid"}))
    assert await controller.reconcile_inference_replicas_once(now=T0) == 1
    scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
        ok=True, sample=ReplicaTelemetrySample(observed_metrics=frozenset(_REQUESTS))
    )
    assert await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=1)) == 0
    assert scraper.keys == []
    assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=2)) == 0


async def test_reviewed_preemption_keeps_provider_deadline_without_surge(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, service, repo, _, _, dep, rep = await _fleet(reviewed=True)
    spawn = AsyncMock(return_value=None)
    monkeypatch.setattr(service, "spawn_inference_replica", spawn)
    await service.record_replica_interruption(
        replica_id=rep.replica_id,
        notice=rec.HostInterruptionNotice(
            kind=rec.InterruptionKind.SPOT_PREEMPTION,
            source=rec.InterruptionSource.WORKER_METADATA,
            detected_at=T0,
            notice_window_s=30,
        ),
    )
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 1
    spawn.assert_not_awaited()
    async with repo.transaction() as tx:
        draining = await tx.get_inference_replica(rep.replica_id)
        assert draining is not None
        assert draining.drain_deadline_at == T0 + timedelta(seconds=30 - dep.drain_policy.safety_margin_s)


async def test_reviewed_drain_does_not_inherit_previous_endpoint_idle_evidence() -> None:
    controller, service, repo, _, _, _, rep = await _fleet(reviewed=True)
    await service.apply_inference_replica_update(
        rep.replica_id,
        state=_RS.DRAINING,
        drain_started_at=T0,
        drain_deadline_at=T0 + timedelta(seconds=120),
        telemetry=rec.InferenceReplicaTelemetry(observed_at=T0 + timedelta(seconds=1), observed_metrics=_REQUESTS),
    )
    await _mark_workload_serving(repo, rep.replica_id, "http://10.0.0.2:8001", "cell-b")
    assert await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=2)) == 1
    assert await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=3)) == 0


async def test_reviewed_autoscale_does_not_act_on_retained_pressure() -> None:
    controller, service, repo, _, _, dep, rep = await _fleet(reviewed=True)
    retained = rep.telemetry.model_copy(update={"observed_metrics": _REQUESTS})
    await service.apply_inference_replica_update(rep.replica_id, telemetry=retained)
    assert await controller.autoscale_inference_deployments_once(now=T0) == 0
    await service.apply_inference_replica_update(rep.replica_id, telemetry=rep.telemetry)
    assert await controller.autoscale_inference_deployments_once(now=T0) == 1
    async with repo.transaction() as tx:
        current = await tx.get_inference_deployment(dep.id)
        assert current is not None and current.desired_replicas > 1


async def test_failed_warn_replacement_retry_is_not_a_transition(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, service, repo, _, events, dep, rep = await _fleet()
    warning = await service.apply_inference_replica_update(
        rep.replica_id, state=_RS.PREEMPTION_WARN, soft_overlap_until=T0 + timedelta(minutes=1)
    )
    spawn = AsyncMock(return_value=None)
    monkeypatch.setattr(service, "spawn_inference_replica", spawn)
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    spawn.assert_awaited_once()
    assert spawn.await_args.kwargs["expected_deployment"] == dep
    assert events == []
    async with repo.transaction() as tx:
        assert await tx.get_inference_replica(rep.replica_id) == warning
        assert not await tx.list_inference_decisions(dep.id)


@pytest.mark.parametrize("turnover", ["endpoint", "workload", "replacement"])
async def test_replacement_rechecks_predecessor_after_claim(monkeypatch: pytest.MonkeyPatch, turnover: str) -> None:
    controller, service, repo, _, _, dep, rep = await _fleet()
    await service.apply_inference_replica_update(
        rep.replica_id, state=_RS.PREEMPTION_WARN, soft_overlap_until=T0 + timedelta(minutes=1)
    )
    spawn = service.spawn_inference_replica

    async def raced_spawn(*args, **kwargs):
        async with repo.transaction() as tx:
            if turnover == "workload":
                child = await tx.get_workload(rep.replica_id)
                await tx.put_workload(child.model_copy(update={"generation": child.generation + 1}))
            else:
                old = await tx.get_inference_replica(rep.replica_id)
                patch = (
                    {"endpoint_url": "http://10.0.0.2:8001"}
                    if turnover == "endpoint"
                    else {"replaced_by_replica_id": "other-replacement"}
                )
                await tx.put_inference_replica(old.model_copy(update=patch))
        return await spawn(*args, **kwargs)

    monkeypatch.setattr(service, "spawn_inference_replica", raced_spawn)
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    async with repo.transaction() as tx:
        assert len(await tx.list_child_workloads(dep.coordinator_workload_id)) == 1
        assert len(await tx.list_inference_replicas(dep.id)) == 1
        assert not await tx.list_inference_decisions(dep.id)


async def test_reviewed_placement_waits_for_requeue_observation_and_reprices_new_generation() -> None:
    controller, service, repo, _, _, dep = await _make_env(target_replicas=1, max_replicas=2)
    pool = _spot_pool().model_copy(update={"unit_prices": {"tpu": 2.0}})
    dep = dep.model_copy(update={"reviewed_hourly_limit": 32.0})
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(dep)
        await tx.put_capacity_pool(pool)
    rep = await service.spawn_inference_replica(dep.id)
    cell = pool.make_cell("retry", autoscale_request_workload_id=rep.replica_id)
    async with repo.transaction() as tx:
        child = await tx.get_workload(rep.replica_id)
        retry = service._build_requeued_workload(child, now=T0)
        await tx.put_workload(retry)
        with pytest.raises(ConflictError):
            await service._require_reviewed_serving_placement(tx, retry, [cell])
    assert await controller.observe_inference_interruptions_once(now=T0) == 1
    async with repo.transaction() as tx:
        await service._require_reviewed_serving_placement(tx, retry, [cell])
        for prices, reason in (({"tpu": 3.0}, "hourly ceiling"), ({"cpu": 0.01}, "priced Spot")):
            changed = cell.model_copy(update={"unit_prices": prices})
            with pytest.raises(ConflictError, match=reason):
                await service._require_reviewed_serving_placement(tx, retry, [changed])
        await tx.put_inference_deployment(dep.model_copy(update={"revision": dep.revision + 1}))
        with pytest.raises(ConflictError):
            await service._require_reviewed_serving_placement(tx, retry, [cell])


async def test_stale_cancellation_does_not_retire_new_workload_generation() -> None:
    controller, _, repo, _, events, dep, rep = await _fleet()
    old = rep.model_copy(update={"state": _RS.DRAINING, "drain_deadline_at": T0})
    async with repo.transaction() as tx:
        await tx.put_inference_replica(old)
        child = await tx.get_workload(rep.replica_id)
        fresh = child.model_copy(update={"generation": child.generation + 1})
        await tx.put_workload(fresh)
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    assert not events
    async with repo.transaction() as tx:
        assert await tx.get_inference_replica(rep.replica_id) == old
        assert await tx.get_workload(rep.replica_id) == fresh
        assert not await tx.list_inference_decisions(dep.id)


@pytest.mark.parametrize("state", [_RS.DRAINING, _RS.REPLACING, _RS.PREEMPTION_WARN])
@pytest.mark.parametrize("serving", [False, True])
async def test_observation_drops_old_retirement_before_reconciling_new_generation(
    state: rec.InferenceReplicaState, serving: bool
) -> None:
    controller, service, repo, _, _, dep, rep = await _fleet()
    await service.apply_inference_replica_update(
        rep.replica_id,
        state=state,
        interruption_notice=_OPERATOR,
        soft_overlap_until=T0,
        drain_started_at=T0,
        drain_deadline_at=T0,
        ready_at=T0,
    )
    async with repo.transaction() as tx:
        child = await tx.get_workload(rep.replica_id)
        await tx.put_workload(child.model_copy(update={"generation": child.generation + 1}))
    if serving:
        # A restarted workload may reuse the same cell and address.
        await _mark_workload_serving(repo, rep.replica_id, rep.endpoint_url, rep.cell_id)
    async with repo.transaction() as tx:
        fresh = await tx.get_workload(rep.replica_id)

    assert await controller.observe_inference_interruptions_once(now=T0) == 1
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    assert await controller.reconcile_inference_replicas_once(now=T0) == 0
    async with repo.transaction() as tx:
        assert await tx.get_workload(rep.replica_id) == fresh
        (current,) = await tx.list_inference_replicas(dep.id)
        assert current.workload_generation == fresh.generation
        assert current.state is (_RS.WARMING if serving else _RS.PROVISIONING)
        assert current.interruption_notice is current.soft_overlap_until is None
        assert current.drain_started_at is current.drain_deadline_at is None
        assert current.ready_at is current.replaced_by_replica_id is None
        assert current.telemetry == rec.InferenceReplicaTelemetry()
        assert not await tx.list_inference_decisions(dep.id)
    if not serving:
        assert current.cell_id is current.endpoint_url is None
        await _mark_workload_serving(repo, rep.replica_id, "http://10.0.0.2:8001", "cell-b")
        assert await controller.observe_inference_interruptions_once(now=T0) == 1
    assert await controller.scrape_inference_telemetry_once(now=T0) == 1
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 0
    async with repo.transaction() as tx:
        (ready,) = await tx.list_inference_replicas(dep.id)
        assert ready.state is _RS.READY and ready.workload_generation == fresh.generation
        assert (await tx.get_workload(rep.replica_id)).state is rec.WorkloadState.RUNNING
