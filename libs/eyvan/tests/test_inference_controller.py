# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Deterministic end-to-end simulation tests for Eyvan's inference controller loops."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from eyvan.config import EyvanSettings
from eyvan.domain.inference_telemetry import ReplicaTelemetrySample
from eyvan.identity.inference_keys import InferenceKeySealer
from eyvan.records import (
    CapacityClass,
    CapacityPoolRecord,
    CellRecord,
    CellState,
    HostInterruptionNotice,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionKind,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceDrainPolicy,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InterruptionKind,
    InterruptionSource,
    LeaseRecord,
    LeaseState,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    ResourceVector,
    Role,
    RoleGrant,
    WorkloadState,
)
from eyvan.server.controller import EyvanController, InferenceTelemetryScrapeResult
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.errors import ConflictError

pytestmark = pytest.mark.fast

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


class _FakeScraper:
    def __init__(self) -> None:
        self.samples: dict[str, InferenceTelemetryScrapeResult] = {}
        self.keys: list[str | None] = []

    async def __call__(
        self,
        *,
        deployment: InferenceDeploymentRecord,
        replica: InferenceReplicaRecord,
        api_key: str | None,
        timeout_s: float,
    ) -> InferenceTelemetryScrapeResult:
        del deployment, timeout_s
        self.keys.append(api_key)
        return self.samples.get(
            replica.replica_id,
            InferenceTelemetryScrapeResult(
                ok=True,
                sample=ReplicaTelemetrySample(
                    running_requests=0,
                    waiting_requests=0,
                    kv_cache_utilization=0.10,
                    tokens_per_second=120.0,
                    ready=True,
                ),
            ),
        )


async def _make_env(
    *,
    min_replicas: int = 1,
    target_replicas: int = 2,
    max_replicas: int = 6,
    autoscale_enabled: bool = False,
) -> tuple[
    EyvanController,
    ControlPlaneService,
    InMemoryRepository,
    _FakeScraper,
    list[tuple[str, str]],
    InferenceDeploymentRecord,
]:
    repo = InMemoryRepository()
    sealer = InferenceKeySealer(b"controller-sim-test-secret-00001")
    service = ControlPlaneService(repo, inference_sealer=sealer)
    scraper = _FakeScraper()
    draining_events: list[tuple[str, str]] = []
    controller = EyvanController(
        repo,
        service,
        settings=EyvanSettings(),
        inference_scraper=scraper,
        on_inference_replica_draining=lambda dep_id, rep_id: draining_events.append((dep_id, rep_id)),
    )
    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="org-a", owner="admin", created_by="admin"))
        await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="admin", created_by="admin"))

    owner = Principal(
        subject="alice",
        grants=(RoleGrant(role=Role.PROJECT_SUBMITTER, org_id="org-a", project_id="proj-a"),),
    )
    dep, _, _ = await service.create_inference_deployment(
        owner,
        org_id="org-a",
        project_id="proj-a",
        slug="qwen3-spot",
        name="Qwen3 Spot Fleet",
        engine_spec=InferenceEngineSpec(
            engine=InferenceEngineKind.ESURGE,
            model="Qwen/Qwen3.8-27B",
            port=8001,
        ),
        capacity_policy=InferenceCapacityPolicy(
            shape="v6e-8",
            zones=("us-central2-b", "us-east5-b"),
            capacity_class=CapacityClass.SPOT,
            spot_strict=True,
        ),
        drain_policy=InferenceDrainPolicy(
            soft_overlap_fraction=0.5,
            max_soft_overlap_s=180,
            min_overlap_notice_s=60,
            drain_timeout_s=120,
            max_surge_replicas=2,
        ),
        autoscale_policy=InferenceAutoscalePolicy(
            enabled=autoscale_enabled,
            min_replicas=min_replicas,
            target_replicas=target_replicas,
            max_replicas=max_replicas,
            scale_up_queue_threshold=4,
            scale_up_kv_utilization=0.80,
            scale_down_kv_utilization=0.25,
            scale_up_cooldown_s=60,
            scale_down_cooldown_s=120,
            idle_scale_to_zero_s=300,
            telemetry_staleness_s=60,
        ),
        idempotency_key="create-controller-sim",
    )
    return controller, service, repo, scraper, draining_events, dep


async def _mark_workload_serving(repo: InMemoryRepository, replica_id: str, endpoint: str, cell_id: str) -> None:
    async with repo.transaction() as tx:
        wl = await tx.get_workload(replica_id)
        assert wl is not None
        cell = CellRecord(
            id=cell_id,
            provider="gcp",
            provider_project="demo-gcp",
            region="us-central2",
            zone="us-central2-b",
            accelerator_type="v6e-8",
            capacity_class=CapacityClass.SPOT,
            capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
            allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
            endpoint="http://10.0.0.10:8100",
            state=CellState.READY,
        )
        await tx.put_cell(cell)
        lease = LeaseRecord(
            id=f"lease-{replica_id}",
            workload_id=replica_id,
            generation=wl.generation,
            cell_id=cell_id,
            org_id=wl.org_id,
            project_id=wl.project_id,
            state=LeaseState.ACTIVE,
            resources=wl.spec.gang,
            fencing_token=f"fence-{replica_id}",
            expires_at=T0 + timedelta(hours=1),
        )
        await tx.put_lease(lease)
        await tx.put_workload(
            wl.model_copy(
                update={
                    "state": WorkloadState.RUNNING,
                    "lease_id": lease.id,
                    "lease_ids": (lease.id,),
                    "service_endpoint": endpoint,
                }
            )
        )


def test_long_maintenance_soft_overlap_and_early_drain_when_replacement_ready() -> None:
    async def _run() -> None:
        controller, _service, repo, scraper, draining_events, dep = await _make_env(target_replicas=2)

        # 1. Converge from 0 -> 2 replicas, bring both to READY.
        assert await controller.reconcile_inference_replicas_once(now=T0) == 2
        async with repo.transaction() as tx:
            reps = await tx.list_inference_replicas(dep.id)
        assert len(reps) == 2
        await _mark_workload_serving(repo, reps[0].replica_id, "http://10.0.0.10:8001", "cell-0")
        await _mark_workload_serving(repo, reps[1].replica_id, "http://10.0.0.11:8001", "cell-1")
        await controller.observe_inference_interruptions_once(now=T0)
        await controller.scrape_inference_telemetry_once(now=T0)
        async with repo.transaction() as tx:
            reps = await tx.list_inference_replicas(dep.id)
        assert all(r.state is InferenceReplicaState.READY for r in reps)

        # 2. Inject a 10-minute GCP maintenance notice via cell observation notice on cell-0.
        controller._cell_interruption_notices["cell-0"] = {
            "kind": "scheduled_maintenance",
            "source": "provider_poll",
            "deadline_at": (T0 + timedelta(minutes=10)).isoformat(),
            "notice_window_s": 600,
            "detail": "TPU upcoming maintenance in 10m",
        }

        # Observe notice -> lifecycle enters PREEMPTION_WARN (180s soft overlap) AND spawns surge replacement!
        await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=5))
        await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=5))
        async with repo.transaction() as tx:
            reps_after = await tx.list_inference_replicas(dep.id)
        by_id = {r.replica_id: r for r in reps_after}
        old_rep = by_id[reps[0].replica_id]
        assert old_rep.state is InferenceReplicaState.PREEMPTION_WARN
        assert old_rep.replaced_by_replica_id is not None
        assert old_rep.soft_overlap_until == T0 + timedelta(seconds=5 + 180)
        replacement = by_id[old_rep.replaced_by_replica_id]
        assert replacement.is_surge is True
        assert replacement.replacing_replica_id == old_rep.replica_id
        assert len(reps_after) == 3

        # 3. Replacement comes up READY after 60s (before the 180s soft-overlap ends!).
        # Keep 2 active requests on old_rep so it stays in DRAINING until they finish.
        scraper.samples[old_rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True,
            sample=ReplicaTelemetrySample(running_requests=2, waiting_requests=0, kv_cache_utilization=0.30),
        )
        await _mark_workload_serving(repo, replacement.replica_id, "http://10.0.0.12:8001", "cell-2")
        t_ready = T0 + timedelta(seconds=65)
        await controller.observe_inference_interruptions_once(now=t_ready)
        await controller.scrape_inference_telemetry_once(now=t_ready)
        await controller.reconcile_inference_lifecycle_once(now=t_ready)

        async with repo.transaction() as tx:
            old_now = await tx.get_inference_replica(old_rep.replica_id)
            repl_now = await tx.get_inference_replica(replacement.replica_id)
        assert repl_now is not None and repl_now.state is InferenceReplicaState.READY
        assert old_now is not None and old_now.state is InferenceReplicaState.DRAINING
        assert (dep.id, old_rep.replica_id) in draining_events

        # 4. In-flight requests on old_rep drain to 0 -> retires old_rep & promotes replacement!
        scraper.samples[old_rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True,
            sample=ReplicaTelemetrySample(running_requests=0, waiting_requests=0, kv_cache_utilization=0.05),
        )
        t_drained = T0 + timedelta(seconds=80)
        await controller.scrape_inference_telemetry_once(now=t_drained)
        await controller.reconcile_inference_lifecycle_once(now=t_drained)
        # Next cycle promotes replacement from surge -> steady state.
        await controller.reconcile_inference_lifecycle_once(now=t_drained + timedelta(seconds=5))

        async with repo.transaction() as tx:
            old_final = await tx.get_inference_replica(old_rep.replica_id)
            repl_final = await tx.get_inference_replica(replacement.replica_id)
            old_wl = await tx.get_workload(old_rep.replica_id)
        assert old_final is not None and old_final.state in {
            InferenceReplicaState.REPLACING,
            InferenceReplicaState.TERMINATED,
        }
        assert old_wl is not None and old_wl.state in {WorkloadState.CANCELLING, WorkloadState.CANCELLED}
        assert repl_final is not None and repl_final.is_surge is False
        assert repl_final.replacing_replica_id is None

    asyncio.run(_run())


def test_short_spot_preemption_skips_overlap_and_drains_immediately() -> None:
    async def _run() -> None:
        controller, service, repo, _scraper, draining_events, dep = await _make_env(target_replicas=1)
        await controller.reconcile_inference_replicas_once(now=T0)
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
        await _mark_workload_serving(repo, rep.replica_id, "http://10.0.0.10:8001", "cell-0")
        await controller.observe_inference_interruptions_once(now=T0)
        await controller.scrape_inference_telemetry_once(now=T0)

        # 30s Spot preemption from worker metadata watcher!
        await service.record_replica_interruption(
            replica_id=rep.replica_id,
            notice=HostInterruptionNotice(
                kind=InterruptionKind.SPOT_PREEMPTION,
                source=InterruptionSource.WORKER_METADATA,
                detected_at=T0 + timedelta(seconds=10),
                deadline_at=T0 + timedelta(seconds=40),
                notice_window_s=30,
                detail="gcp metadata instance/preempted=TRUE",
            ),
        )
        await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=10))
        async with repo.transaction() as tx:
            reps = await tx.list_inference_replicas(dep.id)
        assert len(reps) == 2
        old = next(r for r in reps if r.replica_id == rep.replica_id)
        assert old.state is InferenceReplicaState.DRAINING
        assert old.replaced_by_replica_id is not None
        assert (dep.id, rep.replica_id) in draining_events

    asyncio.run(_run())


def test_autoscale_up_under_kv_pressure_and_scale_to_zero_when_idle() -> None:
    async def _run() -> None:
        controller, _service, repo, scraper, _, dep = await _make_env(
            min_replicas=0,
            target_replicas=1,
            max_replicas=4,
            autoscale_enabled=True,
        )
        await controller.reconcile_inference_replicas_once(now=T0)
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
        await _mark_workload_serving(repo, rep.replica_id, "http://10.0.0.10:8001", "cell-0")
        await controller.observe_inference_interruptions_once(now=T0)

        # Heavy queue + 90% KV pressure -> autoscale scales out 1 -> 2!
        scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True,
            sample=ReplicaTelemetrySample(running_requests=14, waiting_requests=10, kv_cache_utilization=0.90),
        )
        await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=10))
        assert await controller.autoscale_inference_deployments_once(now=T0 + timedelta(seconds=15)) == 1
        async with repo.transaction() as tx:
            dep_up = await tx.get_inference_deployment(dep.id)
        assert dep_up is not None and dep_up.desired_replicas > 1

        # Reconcile spawns the new replica(s).
        spawned_n = await controller.reconcile_inference_replicas_once(now=T0 + timedelta(seconds=15))
        assert spawned_n == dep_up.desired_replicas - 1

        # Now make fleet completely idle for > idle_scale_to_zero_s (300s) and scale back to 1 then 0.
        async with repo.transaction() as tx:
            all_reps = await tx.list_inference_replicas(dep.id)
            dep_cur = await tx.get_inference_deployment(dep.id)
            assert dep_cur is not None
            await tx.put_inference_deployment(dep_cur.model_copy(update={"desired_replicas": 1, "last_request_at": T0}))
            for idx, r in enumerate(all_reps):
                if idx > 0:
                    await tx.delete_inference_replica(r.replica_id)

        scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True,
            sample=ReplicaTelemetrySample(running_requests=0, waiting_requests=0, kv_cache_utilization=0.05),
        )
        t_idle = T0 + timedelta(seconds=400)
        await controller.scrape_inference_telemetry_once(now=t_idle)
        assert await controller.autoscale_inference_deployments_once(now=t_idle) == 1
        async with repo.transaction() as tx:
            dep_zero = await tx.get_inference_deployment(dep.id)
            decisions = await tx.list_inference_decisions(dep.id, limit=5)
        assert dep_zero is not None
        assert dep_zero.desired_replicas == 0
        assert dep_zero.state is InferenceDeploymentState.SCALED_TO_ZERO
        assert decisions[0].kind is InferenceDecisionKind.SCALE_TO_ZERO

        # Reconcile drains the last replica cleanly.
        assert await controller.reconcile_inference_replicas_once(now=t_idle) == 1
        async with repo.transaction() as tx:
            rep_after = await tx.get_inference_replica(rep.replica_id)
        assert rep_after is not None and rep_after.state is InferenceReplicaState.DRAINING

    asyncio.run(_run())


def test_loopback_cell_agent_uses_observed_head_ip_and_self_heals_stale_loopback_endpoint() -> None:
    async def _run() -> None:
        controller, service, repo, _scraper, _draining_events, dep = await _make_env(target_replicas=1)
        assert await controller.reconcile_inference_replicas_once(now=T0) == 1
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
            wl = await tx.get_workload(rep.replica_id)
            assert wl is not None
            cell = CellRecord(
                id="cell-gcp-0",
                provider="gcp-tpu",
                provider_project="demo-gcp",
                region="us-central2",
                zone="us-central2-b",
                accelerator_type="v6e-8",
                capacity_class=CapacityClass.SPOT,
                capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                # Laptop-hosted local cell agent endpoint (must NEVER be mistaken for the TPU VM IP).
                endpoint="http://127.0.0.1:8090",
                state=CellState.READY,
            )
            await tx.put_cell(cell)
            lease = LeaseRecord(
                id=f"lease-{rep.replica_id}",
                workload_id=rep.replica_id,
                cell_id=cell.id,
                org_id=wl.org_id,
                project_id=wl.project_id,
                state=LeaseState.ACTIVE,
                resources=wl.spec.gang,
                fencing_token=f"fence-{rep.replica_id}",
                expires_at=T0 + timedelta(hours=1),
            )
            await tx.put_lease(lease)
            await tx.put_workload(
                wl.model_copy(
                    update={
                        "state": WorkloadState.RUNNING,
                        "lease_id": lease.id,
                        "lease_ids": (lease.id,),
                        "service_endpoint": None,
                    }
                )
            )
            # Simulate a pre-existing stale loopback endpoint persisted before the fix.
            await tx.put_inference_replica(
                rep.model_copy(
                    update={
                        "cell_id": cell.id,
                        "state": InferenceReplicaState.WARMING,
                        "endpoint_url": "http://127.0.0.1:8001",
                        "metrics_url": "http://127.0.0.1:8001/metrics",
                    }
                )
            )

        # Before head_ip is observed, stale loopback endpoint is cleared rather than preserved.
        await controller.observe_inference_interruptions_once(now=T0)
        async with repo.transaction() as tx:
            cleared = await tx.get_inference_replica(rep.replica_id)
        assert cleared is not None
        assert cleared.endpoint_url is None
        assert cleared.metrics_url is None
        snap_before = await service.get_inference_routing_snapshot(dep.id)
        assert snap_before is not None
        assert snap_before.cell_head_ips == {}

        # Once observe_cells records the TPU VM's external IP, replica self-heals to 203.0.113.25:8001.
        controller._cell_head_ips[cell.id] = "203.0.113.25"
        service.record_cell_head_ip(cell.id, "203.0.113.25")
        await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=2))
        async with repo.transaction() as tx:
            healed = await tx.get_inference_replica(rep.replica_id)
        assert healed is not None
        assert healed.endpoint_url == "http://203.0.113.25:8001"
        assert healed.metrics_url == "http://203.0.113.25:8001/metrics"
        snap_after = await service.get_inference_routing_snapshot(dep.id)
        assert snap_after is not None
        assert snap_after.cell_head_ips == {cell.id: "203.0.113.25"}

    asyncio.run(_run())


def _spot_pool() -> CapacityPoolRecord:
    return CapacityPoolRecord(
        id="eyvan-ex-us-central2-b-v6e-8",
        fleet_name="eyvan-ex-us-central2-b",
        node_type="v6e-8",
        provider="gcp",
        capacity_backend="gcp-tpu",
        provider_project="demo-gcp",
        region="us-central2",
        zone="us-central2-b",
        accelerator_type="v6e-8",
        capacity_class=CapacityClass.SPOT,
        capacity=ResourceVector(cpu=360, memory_gib=1440, tpu=8),
        allocatable=ResourceVector(cpu=360, memory_gib=1440, tpu=8),
        agent_endpoint="http://127.0.0.1:8090",
        max_cells=16,
        launch_batch=5,
        upscaling_speed=1.0,
    )


async def _other_deployment(service: ControlPlaneService, dep: InferenceDeploymentRecord) -> InferenceDeploymentRecord:
    other, _, _ = await service.create_inference_deployment(
        Principal(
            subject=dep.owner,
            grants=(RoleGrant(role=Role.PROJECT_SUBMITTER, org_id=dep.org_id, project_id=dep.project_id),),
        ),
        org_id=dep.org_id,
        project_id=dep.project_id,
        slug="other",
        name="Other deployment",
        engine_spec=dep.engine_spec,
        capacity_policy=dep.capacity_policy,
        idempotency_key="create-other",
    )
    return other


async def test_replacement_conflict_records_claimed_drain_and_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, service, repo, _, events, dep = await _make_env(target_replicas=1)
    other = await _other_deployment(service, dep)
    notice = HostInterruptionNotice(
        kind=InterruptionKind.OPERATOR_DRAIN, source=InterruptionSource.OPERATOR, detected_at=T0, notice_window_s=0
    )
    expected = []
    for deployment in (dep, other):
        rep = await service.spawn_inference_replica(deployment.id)
        assert rep is not None
        await service.apply_inference_replica_update(rep.replica_id, state=InferenceReplicaState.READY)
        await service.record_replica_interruption(replica_id=rep.replica_id, notice=notice)
        expected.append((deployment.id, rep.replica_id))
    monkeypatch.setattr(controller, "_cached_inference_deployments", AsyncMock(return_value=[dep, other]))
    spawn = AsyncMock(side_effect=[ConflictError("capacity changed"), None])
    monkeypatch.setattr(service, "spawn_inference_replica", spawn)
    assert await controller.reconcile_inference_lifecycle_once(now=T0) == 2
    assert events == expected
    assert spawn.await_args_list[0].args == (dep.id,)
    async with repo.transaction() as tx:
        for deployment_id, rid in expected:
            draining = await tx.get_inference_replica(rid)
            assert draining.state is InferenceReplicaState.DRAINING and draining.drain_started_at == T0
            decisions = await tx.list_inference_decisions(deployment_id)
            assert [(d.kind, d.replica_id, d.replacement_replica_id) for d in decisions] == [
                (InferenceDecisionKind.DRAIN_START, rid, None)
            ]


async def test_repriced_spawn_does_not_starve_paused_deployment_drain(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    controller, service, repo, _, events, dep = await _make_env(target_replicas=2, max_replicas=2)
    reviewed = dep.model_copy(update={"reviewed_hourly_limit": 16.0})
    pool = _spot_pool().model_copy(update={"unit_prices": {"tpu": 1.0}})
    async with repo.transaction() as tx:
        await tx.put_inference_deployment(reviewed)
        await tx.put_capacity_pool(pool)
    first = await service.spawn_inference_replica(reviewed.id)
    assert first is not None
    other = await _other_deployment(service, dep)
    rep = await service.spawn_inference_replica(other.id)
    assert rep is not None
    paused = other.model_copy(update={"state": InferenceDeploymentState.PAUSED})
    async with repo.transaction() as tx:
        await tx.put_inference_replica(rep.model_copy(update={"state": InferenceReplicaState.READY}))
        await tx.put_inference_deployment(paused)
        await tx.put_capacity_pool(pool.model_copy(update={"unit_prices": {"tpu": 2.0}}))
    monkeypatch.setattr(controller, "_cached_inference_deployments", AsyncMock(return_value=[reviewed, paused]))
    assert await controller.reconcile_inference_replicas_once(now=T0) == 1
    assert events == [(paused.id, rep.replica_id)]
    assert reviewed.id in caplog.text and "Reviewed hourly ceiling exceeded" in caplog.text
    async with repo.transaction() as tx:
        assert list(await tx.list_inference_replicas(reviewed.id)) == [first]
        assert len(await tx.list_child_workloads(reviewed.coordinator_workload_id)) == 1
        draining = await tx.get_inference_replica(rep.replica_id)
        assert draining.state is InferenceReplicaState.DRAINING and draining.drain_started_at == T0


async def test_unexpected_spawn_failure_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, service, *_ = await _make_env()
    monkeypatch.setattr(service, "spawn_inference_replica", AsyncMock(side_effect=RuntimeError("unexpected failure")))
    with pytest.raises(RuntimeError, match="unexpected failure"):
        await controller.reconcile_inference_replicas_once(now=T0)


def test_capacity_planner_bursts_all_pending_replicas_in_one_wave_and_records_telemetry_history() -> None:
    from eyvan.capacity.planning import CapacityPlanner, PoolDemand
    from eyvan.server.service._inference_helpers import select_candidate_pools

    pool_a = _spot_pool()
    existing_cell = pool_a.make_cell("eyvan-ex-us-central2-b-v6e-8-0001").model_copy(update={"state": CellState.READY})

    # Even with 1 existing READY cell and default upscaling_speed=1.0, 7 pending
    # exact replica demands must launch ALL 7 in one parallel burst (not 1 -> 2 -> 4).
    planner = CapacityPlanner((pool_a,), {pool_a.id: [existing_cell]}, T0)
    demand = PoolDemand(
        real_cell_ids=(existing_cell.id,),
        virtual_worker_counts=(1, 1, 1, 1, 1, 1, 1),
        virtual_workload_ids=tuple(f"wl-{i}" for i in range(7)),
    )
    plans = planner.plan({pool_a.id: demand})
    assert len(plans[pool_a.id].launch_worker_counts) == 7

    # Explicit fractional upscaling_speed (< 1.0) still ramps gradually.
    slow_pool = pool_a.model_copy(update={"upscaling_speed": 0.5})
    slow_planner = CapacityPlanner((slow_pool,), {slow_pool.id: [existing_cell]}, T0)
    slow_plans = slow_planner.plan({slow_pool.id: demand})
    assert len(slow_plans[slow_pool.id].launch_worker_counts) == 1

    # Multi-zone pool selection diversifies across distinct zones before doubling up.
    pool_b = pool_a.model_copy(update={"id": "research-us-central2-b-v6e-8", "fleet_name": "research-us-central2-b"})
    pool_c = pool_a.model_copy(
        update={
            "id": "research-asia-northeast1-b-v6e-8",
            "fleet_name": "research-asia-northeast1-b",
            "region": "asia-northeast1",
            "zone": "asia-northeast1-b",
        }
    )

    async def _run() -> None:
        controller, service, repo, scraper, _draining_events, dep = await _make_env(target_replicas=1)
        dep_multi = dep.model_copy(
            update={
                "capacity_policy": InferenceCapacityPolicy(
                    shape="v6e-8",
                    capacity_class=CapacityClass.SPOT,
                    zones=("us-central2-b", "asia-northeast1-b"),
                    multi_zone_race_width=2,
                )
            }
        )
        picked = select_candidate_pools([pool_a, pool_b, pool_c], dep_multi)
        assert [p.zone for p in picked] == ["us-central2-b", "asia-northeast1-b"]

        # Verify telemetry history ring buffer records aggregate TPS & replica samples.
        assert await controller.reconcile_inference_replicas_once(now=T0) == 1
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
        await _mark_workload_serving(repo, rep.replica_id, "http://10.0.0.10:8001", "cell-0")
        await controller.observe_inference_interruptions_once(now=T0)
        scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True,
            sample=ReplicaTelemetrySample(
                running_requests=2,
                waiting_requests=0,
                kv_cache_utilization=0.35,
                tokens_per_second=64.5,
                engine_cache_hit_rate=0.72,
                ttft_ms_ewma=110.0,
            ),
        )
        await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=5))
        await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=10))
        history = service.get_inference_telemetry_history(dep.id)
        assert len(history) == 2
        assert history[-1]["ready_replicas"] == 1
        assert history[-1]["total_tokens_per_second"] == 64.5
        assert history[-1]["mean_ttft_ms"] == 110.0

    asyncio.run(_run())


def test_agent_submit_and_ingress_route_open_exposed_inference_ports(tmp_path) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from eyvan.capacity.drivers.base import CapacityStatus, CellCapabilities, CellObservation, ExecutionWorkloadStatus
    from eyvan.capacity.fleet_state import FleetStateStore, LocalBackend
    from eyvan.worker.agent.app import create_agent_app
    from eyvan.worker.agent.client import CellAgentClient
    from eyvan.worker.agent.models import MutationModel, WorkloadRequest
    from eyvan.worker.agent.service import CellAgentService

    ensured_calls: list[tuple[str, tuple[int, ...]]] = []

    class _FakeCapacity:
        def capabilities(self) -> CellCapabilities:
            return CellCapabilities(
                provider="gcp",
                executor="native-local",
                accelerator_types=("v6e-8",),
                capacity_classes=("spot",),
                capacity_backends=("gcp-tpu",),
            )

        def observe(self, cell_id: str) -> CellObservation:
            return CellObservation(cell_id=cell_id, state=CapacityStatus.HEALTHY, generation=1)

        def ensure_cell_public_ingress_ports(self, cell_id: str, ports: tuple[int, ...]) -> tuple[int, ...]:
            normalized = tuple(sorted(set(ports)))
            ensured_calls.append((cell_id, normalized))
            return normalized

    class _FakeExecutor:
        def submit(self, spec: dict, context: object) -> str:
            del spec, context
            return "remote-1"

        def status(self, remote_id: str) -> dict:
            return {"remote_id": remote_id, "status": ExecutionWorkloadStatus.RUNNING, "message": ""}

        def retire(self, remote_id: str, context: object) -> None:
            del remote_id, context

    class _FakeResolver:
        def resolve(self, cell_id: str, observation: CellObservation) -> _FakeExecutor:
            del cell_id, observation
            return _FakeExecutor()

    state = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    agent_service = CellAgentService(
        capacity=_FakeCapacity(),  # type: ignore[arg-type]
        state=state,
        executors=_FakeResolver(),  # type: ignore[arg-type]
        settings=EyvanSettings(agent_shared_secret="test-secret-agent-123"),
    )
    app = create_agent_app(service=agent_service, settings=EyvanSettings(agent_shared_secret="test-secret-agent-123"))

    # 1. Submitting a workload declaring EYVAN_INFERENCE_PORT + metrics port auto-ensures both ports.
    req = WorkloadRequest(
        mutation=MutationModel(idempotency_key="sub-1", generation=1, fencing_token="fence-1"),
        spec={
            "metadata": {"eyvan_workload_id": "wl-inf-1"},
            "env": {"EYVAN_INFERENCE_PORT": "8001", "EYVAN_INFERENCE_METRICS_PORT": "9091"},
        },
    )
    obs = agent_service.submit("cell-inf-1", req)
    assert obs.remote_id == "remote-1"
    assert ensured_calls == [("cell-inf-1", (8001, 9091))]

    # 2. Control-plane HTTP client calls POST /api/v1/cells/{cell_id}/ingress-ports and handles 404 gracefully.
    ensured_calls.clear()
    with TestClient(app, headers={"Authorization": "Bearer test-secret-agent-123"}) as tc:
        client = CellAgentClient(
            "http://testserver",
            token="test-secret-agent-123",
            client=tc,
        )
        resp = client.ensure_cell_ingress_ports("cell-inf-1", [8001, 8001])
        assert resp is not None
        assert resp.cell_id == "cell-inf-1"
        assert resp.ports == (8001,)
        assert ensured_calls == [("cell-inf-1", (8001,))]

    # 3. Older agent returning 404 is treated as unsupported (None), never an error.
    older_client = CellAgentClient(
        "http://old-agent",
        client=httpx.Client(
            base_url="http://old-agent",
            transport=httpx.MockTransport(lambda _request: httpx.Response(404)),
        ),
    )
    assert older_client.ensure_cell_ingress_ports("cell-inf-1", [8001]) is None


def test_stale_cell_observation_generation_does_not_poison_head_ip_or_interruption_caches() -> None:
    from eyvan.capacity.drivers.base import CapacityStatus
    from eyvan.worker.agent.models import AgentObservation

    async def _run() -> None:
        controller, service, repo, _scraper, _draining_events, _dep = await _make_env(target_replicas=1)
        cell = CellRecord(
            id="cell-gen-test",
            provider="gcp-tpu",
            provider_project="demo-gcp",
            region="us-central2",
            zone="us-central2-b",
            accelerator_type="v6e-8",
            capacity_class=CapacityClass.SPOT,
            capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
            allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
            endpoint="http://127.0.0.1:8090",
            generation=2,
            state=CellState.READY,
        )
        async with repo.transaction() as tx:
            await tx.put_cell(cell)

        controller._cell_head_ips[cell.id] = "203.0.113.25"
        service.record_cell_head_ip(cell.id, "203.0.113.25")
        controller._agent_observed_cells.add(cell.id)
        controller._cell_ingress_ports_synced[(cell.id, (8001,))] = 1.0

        class _StaleAgent:
            def reconcile(self, cell_id: str, request: object) -> AgentObservation:
                del request
                return AgentObservation(
                    cell_id=cell_id,
                    state=CapacityStatus.HEALTHY,
                    generation=1,  # Stale generation!
                    metadata={
                        "head_ip": "198.51.100.99",
                        "interruption_notice": {
                            "kind": "spot_preemption",
                            "source": "provider_poll",
                            "notice_window_s": 0,
                            "detail": "stale gen 1 notice",
                        },
                    },
                )

        controller._agent_factory = lambda _c: _StaleAgent()  # type: ignore[assignment,return-value]
        changed = await controller._observe_cell_once_locked(cell, T0)
        assert changed is False
        assert controller._cell_head_ips[cell.id] == "203.0.113.25"
        assert service.get_cell_head_ip(cell.id) == "203.0.113.25"
        assert cell.id not in controller._cell_interruption_notices

        # Definitive capacity loss must prune per-cell in-memory caches to avoid unbounded growth.
        class _LostAgent:
            def reconcile(self, cell_id: str, request: object) -> AgentObservation:
                del request
                return AgentObservation(
                    cell_id=cell_id,
                    state=CapacityStatus.RELEASED,
                    generation=2,
                )

        controller._agent_factory = lambda _c: _LostAgent()  # type: ignore[assignment,return-value]
        await controller._observe_cell_once_locked(cell, T0 + timedelta(seconds=5))
        assert cell.id not in controller._cell_head_ips
        assert cell.id not in controller._agent_observed_cells
        assert (cell.id, (8001,)) not in controller._cell_ingress_ports_synced

    asyncio.run(_run())


def test_http_scraper_classifies_unreachable_vs_http_status_and_records_warming_probe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from eyvan.server.controller.inference import HttpInferenceTelemetryScraper

    async def _run() -> None:
        controller, _service, repo, scraper, _draining_events, dep = await _make_env(target_replicas=1)
        await controller.reconcile_inference_replicas_once(now=T0)
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
        await _mark_workload_serving(repo, rep.replica_id, "http://203.0.113.25:8001", "cell-0")
        await controller.observe_inference_interruptions_once(now=T0)

        # 1. Verify HttpInferenceTelemetryScraper marks ConnectTimeout as unreachable=True
        #    and HTTP 503 as unreachable=False.
        def _timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("timed out", request=request)

        orig_client = httpx.AsyncClient

        class _TimeoutClient(orig_client):  # type: ignore[misc,valid-type]
            def __init__(self, *args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(_timeout_handler)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _TimeoutClient)
        real_scraper = HttpInferenceTelemetryScraper(allow_loopback=True)
        async with repo.transaction() as tx:
            warm_rep = await tx.get_inference_replica(rep.replica_id)
        assert warm_rep is not None
        res_timeout = await real_scraper(deployment=dep, replica=warm_rep, api_key="secret", timeout_s=2.0)
        assert res_timeout.ok is False
        assert res_timeout.unreachable is True
        assert "ConnectTimeout" in res_timeout.detail

        class _Http503Client(orig_client):  # type: ignore[misc,valid-type]
            def __init__(self, *args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(lambda _req: httpx.Response(503, text="loading"))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _Http503Client)
        res_503 = await real_scraper(deployment=dep, replica=warm_rep, api_key="secret", timeout_s=2.0)
        assert res_503.ok is False
        assert res_503.unreachable is False
        assert "503" in res_503.detail
        monkeypatch.setattr(httpx, "AsyncClient", orig_client)

        # 2. Verify WARMING replica surfaces last_probe_error and clears it upon promotion to READY.
        scraper.results_override = InferenceTelemetryScrapeResult(  # type: ignore[attr-defined]
            ok=False, detail="ConnectTimeout: timed out", unreachable=True
        )
        scraper.samples[rep.replica_id] = scraper.results_override  # type: ignore[attr-defined]
        await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=2))
        async with repo.transaction() as tx:
            warming_now = await tx.get_inference_replica(rep.replica_id)
        assert warming_now is not None
        assert warming_now.state is InferenceReplicaState.WARMING
        assert warming_now.telemetry.consecutive_health_failures == 0
        assert warming_now.telemetry.last_probe_error == "ConnectTimeout: timed out"

        scraper.samples[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=True, sample=ReplicaTelemetrySample(running_requests=0, waiting_requests=0, ready=True)
        )
        await controller.scrape_inference_telemetry_once(now=T0 + timedelta(seconds=4))
        async with repo.transaction() as tx:
            ready_now = await tx.get_inference_replica(rep.replica_id)
        assert ready_now is not None
        assert ready_now.state is InferenceReplicaState.READY
        assert ready_now.telemetry.last_probe_error is None
        assert rep.replica_id not in controller._replica_probe_error_logged

    asyncio.run(_run())
