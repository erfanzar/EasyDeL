# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted invariant tests for controller cycle caching, bounded concurrency, and service primitives."""

from __future__ import annotations

import asyncio
import threading
import time
import typing as tp
from collections import Counter
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from eyvan._internal.build_identity import build_identity
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, CapacityStatus, ExecutionWorkloadStatus
from eyvan.config import EyvanSettings
from eyvan.domain import Scheduler
from eyvan.records import (
    BudgetRecord,
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    OutboxRecord,
    OutboxState,
    PolicyRecord,
    Principal,
    QuotaRecord,
    ResourceGang,
    ResourceVector,
    Role,
    RoleGrant,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.controller import EyvanController
from eyvan.server.controller._support import LeaderPhase, _LeaderCycleCache
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository, create_schema
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane.shared import (
    build_audit_event,
    check_expected_cas,
    coerce_enum,
    coerce_model,
    coerce_string_dict,
    require_record,
    run_idempotent_tx,
    validate_state_transition,
)
from eyvan.server.service.errors import ConflictError, InputError, NotFoundError
from eyvan.server.service.scheduling import CoreSchedulingService
from eyvan.worker.agent.client import CellAgentUnavailableError
from eyvan.worker.agent.models import AgentObservation, WorkloadObservation


class _CountingSession:
    def __init__(self, inner: tp.Any, counts: Counter[str]) -> None:
        self._inner = inner
        self._counts = counts

    def __getattr__(self, name: str) -> tp.Any:
        attr = getattr(self._inner, name)
        if callable(attr) and name.startswith(("list_", "get_", "put_")):

            async def _wrapped(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
                self._counts[name] += 1
                return await attr(*args, **kwargs)

            return _wrapped
        return attr


class _CountingRepository:
    def __init__(self, inner: InMemoryRepository) -> None:
        self._inner = inner
        self.counts: Counter[str] = Counter()

    def reset_counts(self) -> None:
        self.counts.clear()

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[tp.Any]:
        self.counts["transaction"] += 1
        async with self._inner.transaction() as tx:
            yield _CountingSession(tx, self.counts)

    @asynccontextmanager
    async def snapshot(self) -> tp.AsyncIterator[tp.Any]:
        self.counts["snapshot"] += 1
        async with self._inner.snapshot() as tx:
            yield _CountingSession(tx, self.counts)

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._inner, name)


class _FakeAgent:
    def __init__(
        self,
        *,
        status_delay_s: float = 0.0,
        outcomes: dict[str, str] | None = None,
        reconcile_log: list[tuple[str, int]] | None = None,
    ) -> None:
        self._delay_s = status_delay_s
        self._outcomes = outcomes or {}
        self.reconcile_log = reconcile_log if reconcile_log is not None else []
        self.workload_calls = 0

    def reconcile(self, cell_id: str, request: tp.Any) -> AgentObservation:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        gen = int(request.mutation.generation)
        self.reconcile_log.append((cell_id, gen))
        return AgentObservation(cell_id=cell_id, state=CapacityStatus.HEALTHY, generation=gen)

    def apply_capacity(self, cell_id: str, request: tp.Any) -> AgentObservation:
        return self.reconcile(cell_id, request)

    def build(self) -> tp.Any:
        return build_identity()

    def worker_builds(self, _cell_id: str) -> list[dict[str, tp.Any]]:
        return []

    def inventory(self) -> list[dict[str, tp.Any]]:
        return []

    def workload(self, _cell_id: str, remote_id: str) -> WorkloadObservation:
        self.workload_calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        outcome = self._outcomes.get(remote_id, "running")
        if outcome == "transport_error":
            raise CellAgentUnavailableError("simulated transient network blip")
        if outcome == "succeeded":
            return WorkloadObservation(remote_id=remote_id, status=ExecutionWorkloadStatus.SUCCEEDED)
        if outcome == "failed":
            return WorkloadObservation(
                remote_id=remote_id,
                status=ExecutionWorkloadStatus.FAILED,
                message="simulated exit 1",
            )
        return WorkloadObservation(remote_id=remote_id, status=ExecutionWorkloadStatus.RUNNING)


def _fleet_admin() -> Principal:
    return Principal(subject="admin", grants=(RoleGrant(role=Role.FLEET_ADMIN),))


def _make_cell(idx: int, *, state: CellState = CellState.READY) -> CellRecord:
    return CellRecord(
        id=f"cell-{idx:03d}",
        provider="gcp",
        provider_project="test-project",
        region="us-central2",
        zone="us-central2-b",
        state=state,
        capacity=ResourceVector(cpu=8, memory_gib=64, tpu=8),
        allocatable=ResourceVector(cpu=8, memory_gib=64, tpu=8),
        accelerator_type="v5p-8",
        capacity_class="spot",
        endpoint=f"http://192.0.2.{(idx % 250) + 1}:8090",
        unit_prices={"tpu": 2.0},
    )


def _make_workload(
    idx: int,
    *,
    state: WorkloadState = WorkloadState.RUNNING,
    lease_id: str | None = None,
    remote_id: str | None = None,
) -> WorkloadRecord:
    spec = WorkloadDefinition(
        name=f"job-{idx:03d}",
        execution=CommandExecution(command="python train.py"),
        gang=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=4, memory_gib=16, tpu=8)),
        capacity_class="spot",
        estimated_duration_seconds=3600,
    )
    return WorkloadRecord(
        id=f"wl_{idx:03d}",
        org_id="acme",
        project_id="research",
        created_by="alice",
        spec=spec,
        state=state,
        generation=1,
        attempt=1,
        lease_id=lease_id,
        lease_ids=(lease_id,) if lease_id is not None else (),
        remote_id=remote_id,
    )


def _make_lease(idx: int, workload: WorkloadRecord, cell: CellRecord) -> LeaseRecord:
    return LeaseRecord(
        id=f"lease_{idx:03d}",
        workload_id=workload.id,
        cell_id=cell.id,
        cell_generation=cell.generation,
        org_id=workload.org_id,
        project_id=workload.project_id,
        resources=workload.spec.gang,
        hourly_cost=16.0,
        reserved_cost=16.0,
        resource_hours_reserved=ResourceVector(tpu=8),
        generation=workload.generation,
        fencing_token=f"fence-{idx:03d}",
        state=LeaseState.ACTIVE,
        expires_at=utcnow() + timedelta(hours=1),
    )


async def _seed_fleet(repo: InMemoryRepository, count: int) -> tuple[list[CellRecord], list[WorkloadRecord]]:
    cells: list[CellRecord] = []
    workloads: list[WorkloadRecord] = []
    async with repo.transaction() as tx:
        for idx in range(count):
            cell = _make_cell(idx)
            lease_id = f"lease_{idx:03d}"
            workload = _make_workload(idx, state=WorkloadState.RUNNING, lease_id=lease_id, remote_id=f"rem_{idx:03d}")
            lease = _make_lease(idx, workload, cell)
            await tx.put_cell(cell)
            await tx.put_workload(workload)
            await tx.put_lease(lease)
            cells.append(cell)
            workloads.append(workload)
    return cells, workloads


@pytest.mark.asyncio
async def test_leader_cycle_cache_shares_reads_and_clears_after_cycle() -> None:
    """Full leader cycle shares read snapshots across phases and retains zero cache state afterward."""

    inner = InMemoryRepository()
    await _seed_fleet(inner, 20)
    repo = _CountingRepository(inner)
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())  # type: ignore[arg-type]
    agent = _FakeAgent()
    settings = EyvanSettings(
        controller_enabled=False,
        scheduler_interval_s=0.0,
        cell_reconcile_interval_s=0.0,
        service_health_interval_s=1.0,
        service_replica_lifecycle_interval_s=1.0,
        service_autoscale_interval_s=1.0,
        service_reconcile_interval_s=1.0,
        inference_reconcile_interval_s=1.0,
        inference_telemetry_interval_s=1.0,
        inference_autoscale_interval_s=1.0,
        cell_billing_interval_s=1.0,
        grant_expiry_interval_s=1.0,
        cell_stage_interval_s=1.0,
        log_archive_interval_s=0.0,
        retention_interval_s=0.0,
        metrics_export_interval_s=0.0,
        webhook_delivery_interval_s=0.0,
        lease_ttl_s=120,
    )
    controller = EyvanController(
        repo,  # type: ignore[arg-type]
        service,
        settings=settings,
        agent_factory=lambda _cell: agent,  # type: ignore[arg-type]
    )
    skip_bg = {"collect-artifacts": 1e12, "mark-superseded": 1e12}
    try:
        # Warm one cycle to populate initial heartbeat state, then measure steady-state cycle.
        await controller._run_leader_phases(now=0.0, due=dict(skip_bg))
        assert controller._cycle_cache is None

        repo.reset_counts()
        await controller._run_leader_phases(now=100.0, due=dict(skip_bg))
        assert controller._cycle_cache is None
        # Shared cycle cache eliminates per-phase redundant full scans (1 foreground scan + 1 cell-billing tx).
        assert repo.counts["list_cells"] <= 2
        assert repo.counts["list_workloads"] == 1
        assert repo.counts["list_leases"] <= 2
        # Steady-state healthy cells/workloads open near-zero write transactions.
        assert repo.counts["transaction"] <= 2
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_leader_cycle_cache_clears_on_phase_exception() -> None:
    """An exception inside a leader phase must still tear down the per-cycle cache cleanly."""

    repo = InMemoryRepository()
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    controller = EyvanController(repo, service, settings=EyvanSettings(lease_ttl_s=120))
    try:

        async def _boom() -> None:
            assert controller._cycle_cache is not None
            await controller._cached_non_deleted_cells()
            raise RuntimeError("injected phase error")

        controller._leader_phases = lambda: (LeaderPhase(name="boom", interval_s=0.0, run=_boom),)  # type: ignore[method-assign]
        await controller._run_leader_phases(now=10.0, due={})
        assert controller._cycle_cache is None
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_observe_cells_heartbeat_fast_path_and_concurrent_mutation_safety() -> None:
    """Steady-state healthy cells open zero write transactions while concurrent mutations remain respected."""

    inner = InMemoryRepository()
    cells, _ = await _seed_fleet(inner, 25)
    repo = _CountingRepository(inner)
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())  # type: ignore[arg-type]
    agent = _FakeAgent()
    controller = EyvanController(
        repo,  # type: ignore[arg-type]
        service,
        settings=EyvanSettings(lease_ttl_s=120),
        agent_factory=lambda _cell: agent,  # type: ignore[arg-type]
    )
    try:
        # First pass establishes heartbeat baseline.
        await controller.observe_cells_once()
        repo.reset_counts()
        # Second pass on unchanged READY cells should open 0 write transactions.
        await controller.observe_cells_once()
        assert repo.counts["transaction"] == 0

        # Mutate one cell concurrently to DRAINING and verify observation does not overwrite it to READY.
        target = cells[0]
        async with inner.transaction() as tx:
            stored = await tx.get_cell(target.id)
            assert stored is not None
            await tx.put_cell(
                stored.model_copy(update={"state": CellState.DRAINING, "generation": stored.generation + 1})
            )

        await controller.observe_cells_once()
        async with inner.transaction() as tx:
            after = await tx.get_cell(target.id)
            assert after is not None
            assert after.state is CellState.DRAINING
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_parallel_observe_workloads_concurrency_and_transition_parity() -> None:
    """Bounded parallel workload observation accelerates slow agent RPCs and preserves exact transitions."""

    repo = InMemoryRepository()
    await _seed_fleet(repo, 24)
    outcomes: dict[str, str] = {}
    for idx in range(24):
        rid = f"rem_{idx:03d}"
        if idx < 8:
            outcomes[rid] = "running"
        elif idx < 16:
            outcomes[rid] = "succeeded"
        elif idx < 20:
            outcomes[rid] = "failed"
        else:
            outcomes[rid] = "transport_error"

    agent = _FakeAgent(status_delay_s=0.03, outcomes=outcomes)
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    controller = EyvanController(
        repo,
        service,
        settings=EyvanSettings(lease_ttl_s=120),
        agent_factory=lambda _cell: agent,  # type: ignore[arg-type]
    )
    try:
        start = time.perf_counter()
        await controller.observe_workloads_once()
        elapsed = time.perf_counter() - start
        # Sequential 24 * 30ms = 720ms; parallel bounded completes well under 450ms.
        assert elapsed < 0.45, f"expected parallel observation <0.45s, got {elapsed:.3f}s"
        assert agent.workload_calls == 24

        async with repo.transaction() as tx:
            for idx in range(24):
                wl = await tx.get_workload(f"wl_{idx:03d}")
                assert wl is not None
                if idx < 8:
                    assert wl.state is WorkloadState.RUNNING
                elif idx < 16:
                    assert wl.state is WorkloadState.SUCCEEDED
                elif idx < 20:
                    assert wl.state is WorkloadState.FAILED
                else:
                    # Transient transport errors must never spuriously fail a running workload.
                    assert wl.state is WorkloadState.RUNNING
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_controller_close_releases_io_executor_without_thread_leaks() -> None:
    """Repeated controller create/observe/close churn must tear down the bounded executor cleanly."""

    repo = InMemoryRepository()
    await _seed_fleet(repo, 8)
    agent = _FakeAgent()
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    baseline_threads = threading.active_count()

    for _ in range(5):
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(lease_ttl_s=120),
            agent_factory=lambda _cell: agent,  # type: ignore[arg-type]
        )
        await controller.observe_workloads_once()
        assert controller._io_executor is not None
        await controller.close()
        assert controller._io_executor is None

    # Allow OS thread exit settling, then assert no leaked worker threads remain.
    await asyncio.sleep(0.05)
    assert threading.active_count() <= baseline_threads + 1


def test_core_scheduling_service_zero_pending_and_active_parity() -> None:
    """CoreSchedulingService matches pure Scheduler on zero-pending, orphan-lease error, and active snapshots."""

    cells = [_make_cell(i) for i in range(20)]
    running_wl = _make_workload(0, state=WorkloadState.RUNNING, lease_id="lease_000", remote_id="rem_000")
    active_lease = _make_lease(0, running_wl, cells[0])

    fast = CoreSchedulingService(use_native=False)
    empty = fast.schedule([running_wl], cells, leases=[active_lease])
    assert empty.placements == ()
    assert empty.infeasibilities == ()
    assert empty.preemptions == ()
    assert empty.considered_order == ()

    # Orphan active lease must still raise ValueError on zero-pending fast path.
    with pytest.raises(ValueError, match="references a missing workload"):
        fast.schedule([], cells, leases=[active_lease])

    # Custom Scheduler subclass must still be invoked even with zero pending workloads.
    called = False

    class _SpyScheduler(Scheduler):
        def schedule(self, workloads, cells, **kwargs):
            nonlocal called
            called = True
            return super().schedule(workloads, cells, **kwargs)

    CoreSchedulingService(_SpyScheduler()).schedule([running_wl], cells, leases=[active_lease])
    assert called is True

    # Active-pending parity between fast adapter and pure reference scheduler.
    pending = [_make_workload(i, state=WorkloadState.PENDING) for i in range(1, 15)]
    budgets = [BudgetRecord(org_id="acme", project_id="research", limit=10000.0, updated_by="test")]
    quotas = [
        QuotaRecord(
            org_id="acme",
            project_id="research",
            limits=ResourceVector(cpu=500, memory_gib=5000, tpu=500),
            updated_by="test",
        )
    ]
    policies = [PolicyRecord(org_id="acme", project_id="research", updated_by="test")]
    res_fast = fast.schedule(pending, cells, budgets=budgets, quotas=quotas, policies=policies)
    res_ref = CoreSchedulingService(Scheduler()).schedule(
        pending, cells, budgets=budgets, quotas=quotas, policies=policies
    )
    assert [(p.workload_id, p.lease.cell_id) for p in res_fast.placements] == [
        (p.workload_id, p.lease.cell_id) for p in res_ref.placements
    ]
    assert [(f.workload_id, f.code) for f in res_fast.infeasibilities] == [
        (f.workload_id, f.code) for f in res_ref.infeasibilities
    ]


@pytest.mark.asyncio
async def test_outbox_delivery_preserves_same_aggregate_order() -> None:
    """Outbox claiming and dispatch processes same-aggregate commands strictly in order."""

    repo = InMemoryRepository()
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    reconcile_log: list[tuple[str, int]] = []
    agent = _FakeAgent(status_delay_s=0.01, reconcile_log=reconcile_log)
    controller = EyvanController(
        repo,
        service,
        settings=EyvanSettings(lease_ttl_s=120),
        agent_factory=lambda _cell: agent,  # type: ignore[arg-type]
    )
    cell_same = _make_cell(1, state=CellState.REGISTERING).model_copy(update={"generation": 2})
    cell_other = _make_cell(2, state=CellState.REGISTERING)
    now = utcnow()
    cmds = [
        OutboxRecord(
            id="cmd-same-1",
            topic="capacity.apply",
            aggregate_type="cell",
            aggregate_id=cell_same.id,
            idempotency_key="k1",
            generation=1,
            created_at=now - timedelta(seconds=2),
            available_at=now - timedelta(seconds=2),
        ),
        OutboxRecord(
            id="cmd-same-2",
            topic="capacity.apply",
            aggregate_type="cell",
            aggregate_id=cell_same.id,
            idempotency_key="k2",
            generation=2,
            created_at=now - timedelta(seconds=1),
            available_at=now - timedelta(seconds=1),
        ),
        OutboxRecord(
            id="cmd-other-1",
            topic="capacity.apply",
            aggregate_type="cell",
            aggregate_id=cell_other.id,
            idempotency_key="k3",
            generation=1,
            created_at=now - timedelta(seconds=2),
            available_at=now - timedelta(seconds=2),
        ),
    ]
    async with repo.transaction() as tx:
        await tx.put_cell(cell_same)
        await tx.put_cell(cell_other)
        for cmd in cmds:
            await tx.put_outbox(cmd)

    try:
        # First pass claims cmd-same-1 (superseded by gen 2 -> settled) and cmd-other-1;
        # second pass dispatches cmd-same-2 (current gen 2) strictly after cmd-same-1.
        await controller.dispatch_outbox_once()
        await controller.dispatch_outbox_once()
        async with repo.transaction() as tx:
            c1 = await tx.get_outbox("cmd-same-1")
            c2 = await tx.get_outbox("cmd-same-2")
            c3 = await tx.get_outbox("cmd-other-1")
            assert c1 is not None and c1.state is OutboxState.SUCCEEDED
            assert c2 is not None and c2.state is OutboxState.SUCCEEDED
            assert c3 is not None and c3.state is OutboxState.SUCCEEDED
            assert c1.updated_at <= c2.updated_at
        assert (cell_other.id, 1) in reconcile_log
        assert (cell_same.id, 2) in reconcile_log
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_shared_control_plane_primitives() -> None:
    """Shared _control_plane primitives enforce CAS, transitions, coercion, audit, and idempotency."""

    evt = build_audit_event(actor="alice", entity_type="cell", entity_id="cell-1", action="cell.created")
    assert evt.id.startswith("evt_") and evt.actor == "alice" and evt.entity_id == "cell-1"

    assert require_record("ok", "cell", "cell-1") == "ok"
    with pytest.raises(NotFoundError, match="cell 'cell-1' was not found"):
        require_record(None, "cell", "cell-1")

    cell = _make_cell(1)
    check_expected_cas(cell, "cell", expected_generation=1, expected_state=CellState.READY)
    with pytest.raises(ConflictError, match="expected generation 2"):
        check_expected_cas(cell, "cell", expected_generation=2)
    with pytest.raises(ConflictError, match="expected state draining"):
        check_expected_cas(cell, "cell", expected_state=CellState.DRAINING)

    validate_state_transition(
        CellState.READY,
        CellState.DRAINING,
        allowed={CellState.READY: frozenset({CellState.DRAINING})},
        label="cell",
    )
    with pytest.raises(ConflictError, match="cannot transition"):
        validate_state_transition(
            CellState.READY,
            CellState.DELETED,
            allowed={CellState.READY: frozenset({CellState.DRAINING})},
            label="cell",
        )

    assert coerce_enum(CellState, "READY", label="cell state") is CellState.READY
    with pytest.raises(InputError, match="invalid cell state"):
        coerce_enum(CellState, "bogus", label="cell state")

    vec = coerce_model(ResourceVector, {"cpu": 4, "tpu": 8}, label="resources")
    assert vec.cpu == 4 and vec.tpu == 8
    with pytest.raises(InputError, match="invalid resources"):
        coerce_model(ResourceVector, {"cpu": -5}, label="resources")

    assert coerce_string_dict({"a": "b"}, label="labels") == {"a": "b"}
    with pytest.raises(InputError, match="string key/value"):
        coerce_string_dict({"a": 1}, label="labels")  # type: ignore[dict-item]

    repo = InMemoryRepository()
    service = ControlPlaneService(repo)
    cell_in = _make_cell(7)

    async def _apply(tx: tp.Any, _key: str) -> tuple[CellRecord, str]:
        await tx.put_cell(cell_in)
        return cell_in, cell_in.id

    async def _load(tx: tp.Any, cid: str) -> CellRecord | None:
        return await tx.get_cell(cid)

    created, replayed = await run_idempotent_tx(
        service,
        scope="fleet",
        operation="test.cell",
        idempotency_key="idem-cell-7",
        fingerprint_payload={"id": cell_in.id, "v": 1},
        load_existing=_load,
        apply_fn=_apply,
        resource_type="cell",
    )
    assert created.id == cell_in.id and replayed is False

    again, replayed2 = await run_idempotent_tx(
        service,
        scope="fleet",
        operation="test.cell",
        idempotency_key="idem-cell-7",
        fingerprint_payload={"id": cell_in.id, "v": 1},
        load_existing=_load,
        apply_fn=_apply,
        resource_type="cell",
    )
    assert again.id == cell_in.id and replayed2 is True

    with pytest.raises(ConflictError):
        await run_idempotent_tx(
            service,
            scope="fleet",
            operation="test.cell",
            idempotency_key="idem-cell-7",
            fingerprint_payload={"id": cell_in.id, "v": 2},
            load_existing=_load,
            apply_fn=_apply,
            resource_type="cell",
        )


@pytest.mark.asyncio
async def test_schedule_once_preloaded_parity_and_zero_scan_fast_path() -> None:
    """schedule_once(preloaded=...) matches direct schedule_once and skips DB scans when zero pending work exists."""

    inner = InMemoryRepository()
    cells, workloads = await _seed_fleet(inner, 6)
    idle_cell = _make_cell(99)
    pending_wl = _make_workload(99, state=WorkloadState.PENDING)
    async with inner.transaction() as tx:
        await tx.put_cell(idle_cell)
        await tx.put_workload(pending_wl)
        leases = list(await tx.list_leases())

    repo = _CountingRepository(inner)
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())  # type: ignore[arg-type]
    admin = _fleet_admin()

    # 1. Exact parity with pending workload present (preloaded skips list_workloads/list_cells/list_leases).
    direct = await service.schedule_once(admin)
    repo.reset_counts()
    preloaded_res = await service.schedule_once(
        admin,
        preloaded=([*workloads, pending_wl], [*cells, idle_cell], leases),
    )
    assert [(p.workload_id, p.lease.cell_id) for p in preloaded_res.placements] == [
        (p.workload_id, p.lease.cell_id) for p in direct.placements
    ]
    assert preloaded_res.infeasibilities == direct.infeasibilities
    assert preloaded_res.preemptions == direct.preemptions
    assert repo.counts["list_workloads"] == 0
    assert repo.counts["list_cells"] == 0
    assert repo.counts["list_leases"] == 0

    # 2. Zero-pending preloaded fast-path executes 0 repository reads at all.
    repo.reset_counts()
    empty_res = await service.schedule_once(admin, preloaded=(workloads, cells, leases))
    assert empty_res.placements == ()
    assert empty_res.infeasibilities == ()
    assert empty_res.preemptions == ()
    assert sum(repo.counts.values()) == 0


@pytest.mark.asyncio
async def test_leader_cycle_cache_disabled_without_repo_revision_and_invalidates_workloads_on_queue_denial(
    tmp_path: Path,
) -> None:
    """Cycle cache disables itself on SqlAlchemyRepository and invalidates workloads on queue admission denial."""

    # 1. _LeaderCycleCache refuses to store or serve entries when revision is None.
    cache = _LeaderCycleCache()
    cache.set("workloads", ["stale"], None)
    assert cache.get("workloads", None) == (False, None)

    # 2. SqlAlchemyRepository has no committed_revision, so concurrent writes stay immediately visible across phases.
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cycle_cache.db'}")
    await create_schema(engine)
    sql_repo = SqlAlchemyRepository(engine)
    sql_service = ControlPlaneService(sql_repo, scheduler=CoreSchedulingService())
    sql_controller = EyvanController(sql_repo, sql_service, settings=EyvanSettings(controller_enabled=False))
    seen_phase2: list[str] = []
    try:
        assert sql_controller._repo_revision() is None

        async def _phase1() -> None:
            assert sql_controller._cycle_cache is None
            assert await sql_controller._cached_non_terminal_workloads() == []
            async with sql_repo.transaction() as tx:
                await tx.put_workload(_make_workload(42, state=WorkloadState.PENDING))

        async def _phase2() -> None:
            assert sql_controller._cycle_cache is None
            seen_phase2.extend(w.id for w in await sql_controller._cached_non_terminal_workloads())

        sql_controller._leader_phases = lambda: (  # type: ignore[method-assign]
            LeaderPhase(name="p1", interval_s=0.0, run=_phase1),
            LeaderPhase(name="p2", interval_s=0.0, run=_phase2),
        )
        await sql_controller._run_leader_phases(now=10.0, due={})
        assert seen_phase2 == ["wl_042"]
    finally:
        await sql_controller.close()
        await engine.dispose()

    # 3. Queue-admission denial inside cell observation invalidates both cells and workloads in _cycle_cache.
    class _QueueDeniedAgent(_FakeAgent):
        def reconcile(self, cell_id: str, request: tp.Any) -> AgentObservation:
            return AgentObservation(
                cell_id=cell_id,
                state=CapacityStatus.PROVIDER_ERROR,
                generation=int(request.mutation.generation),
                failure_code=CapacityProviderFailureCode.QUEUE_ADMISSION_DENIED,
                detail="queued resource rejected by provider",
            )

    mem_repo = InMemoryRepository()
    pending_wl = _make_workload(1, state=WorkloadState.PENDING)
    denied_cell = _make_cell(1, state=CellState.REGISTERING).model_copy(
        update={
            "autoscale_request_workload_id": pending_wl.id,
            "provider_phase": CapacityStatus.PROVISIONING,
        }
    )
    async with mem_repo.transaction() as tx:
        await tx.put_workload(pending_wl)
        await tx.put_cell(denied_cell)

    mem_service = ControlPlaneService(mem_repo, scheduler=CoreSchedulingService())
    mem_controller = EyvanController(
        mem_repo,
        mem_service,
        settings=EyvanSettings(controller_enabled=False, lease_ttl_s=120),
        agent_factory=lambda _cell: _QueueDeniedAgent(),  # type: ignore[arg-type]
    )
    after_ids: list[str] = []
    try:

        async def _prime() -> None:
            assert mem_controller._cycle_cache is not None
            primed = await mem_controller._cached_non_terminal_workloads()
            assert [w.id for w in primed] == [pending_wl.id]
            assert "workloads" in mem_controller._cycle_cache._entries

        async def _observe() -> None:
            await mem_controller.observe_cells_once()
            assert mem_controller._cycle_cache is not None
            assert "cells" not in mem_controller._cycle_cache._entries
            assert "workloads" not in mem_controller._cycle_cache._entries

        async def _verify() -> None:
            after_ids.extend(w.id for w in await mem_controller._cached_non_terminal_workloads())

        mem_controller._leader_phases = lambda: (  # type: ignore[method-assign]
            LeaderPhase(name="prime", interval_s=0.0, run=_prime),
            LeaderPhase(name="observe", interval_s=0.0, run=_observe),
            LeaderPhase(name="verify", interval_s=0.0, run=_verify),
        )
        await mem_controller._run_leader_phases(now=20.0, due={})
        assert after_ids == []
        async with mem_repo.transaction() as tx:
            stored = await tx.get_workload(pending_wl.id)
            assert stored is not None and stored.state is WorkloadState.FAILED
    finally:
        await mem_controller.close()


@pytest.mark.asyncio
async def test_workload_settlement_strict_fencing_signatures_reject_unknown_kwargs() -> None:
    """Settlement fencing kwargs reject misspelled keys and enforce required requeue_unstarted_workload fences."""

    repo = InMemoryRepository()
    service = ControlPlaneService(repo, scheduler=CoreSchedulingService())
    admin = _fleet_admin()
    cell0 = _make_cell(0)
    wl0 = _make_workload(0, state=WorkloadState.LEASED, lease_id="lease_000", remote_id=None)
    lease0 = _make_lease(0, wl0, cell0).model_copy(update={"state": LeaseState.PENDING})
    cell1 = _make_cell(1)
    wl1 = _make_workload(1, state=WorkloadState.RUNNING, lease_id="lease_001", remote_id="rem_001")
    lease1 = _make_lease(1, wl1, cell1)
    dummy_cmd = OutboxRecord(
        id="cmd-dispatch-1",
        topic="workload.dispatch",
        aggregate_type="workload",
        aggregate_id=wl1.id,
        idempotency_key="k-dispatch",
        generation=wl1.generation,
    )
    async with repo.transaction() as tx:
        await tx.put_cell(cell0)
        await tx.put_workload(wl0)
        await tx.put_lease(lease0)
        await tx.put_cell(cell1)
        await tx.put_workload(wl1)
        await tx.put_lease(lease1)

    # Required keyword-only fence parameters on requeue_unstarted_workload cannot be omitted or misspelled.
    with pytest.raises(TypeError):
        await service.requeue_unstarted_workload(admin, wl0.id, scheduling_reason="retry")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        await service.requeue_unstarted_workload(
            admin,
            wl0.id,
            scheduling_reason="retry",
            expected_gen=1,  # type: ignore[call-arg]
        )

    # Misspelled fencing kwargs on terminal/preempted/failed settlement raise TypeError without mutating state.
    with pytest.raises(TypeError):
        await service.settle_terminal_workload(
            admin,
            wl1.id,
            WorkloadState.SUCCEEDED,
            expected_gen=1,  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        await service.settle_preempted_workload(admin, wl1.id, expected_gen=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        await service.settle_preempted_workload(
            admin,
            wl1.id,
            expected_dispatch_command=dummy_cmd,  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        await service.settle_failed_workload(admin, wl1.id, expected_gen=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        await service.settle_failed_workload(
            admin,
            wl1.id,
            expected_dispatch_command=dummy_cmd,  # type: ignore[call-arg]
        )

    async with repo.transaction() as tx:
        still_running = await tx.get_workload(wl1.id)
        assert still_running is not None and still_running.state is WorkloadState.RUNNING

    # Valid fully fenced requeue_unstarted_workload still succeeds cleanly.
    resumed, released = await service.requeue_unstarted_workload(
        admin,
        wl0.id,
        scheduling_reason="cell unavailable before start",
        expected_generation=wl0.generation,
        expected_lease_id=lease0.id,
        expected_cell_generation=cell0.generation,
        expected_cell_state=cell0.state,
        expected_unavailable_reason=cell0.unavailable_reason,
        expected_cell_id=cell0.id,
    )
    assert resumed.state is WorkloadState.PENDING
    assert released.state is LeaseState.RELEASED


@pytest.mark.asyncio
async def test_dynamic_controller_and_service_caches_stay_bounded_under_churn() -> None:
    """Dynamic entity caches in ControlPlaneService and EyvanController stay strictly bounded under key churn."""

    repo = InMemoryRepository()
    service = ControlPlaneService(repo)
    controller = EyvanController(repo, service, settings=EyvanSettings(controller_enabled=False))
    try:
        for idx in range(5000):
            service.record_cell_head_ip(f"cell-churn-{idx}", f"192.0.2.{(idx % 250) + 1}")
        assert len(service._cell_head_ip_cache()) <= 4096

        for idx in range(2500):
            service.record_inference_telemetry_sample(f"dep-churn-{idx}", {"ready_replicas": 1})
        assert len(service._telemetry_history_store()) <= 2048

        for idx in range(5000):
            controller._acquisition_backoff_announcements[f"stale-pool-{idx}"] = f"cell:{idx}"
        await controller._announce_acquisition_backoffs((), {}, {}, utcnow())
        assert controller._acquisition_backoff_announcements == {}

        # Per-cell ephemeral controller hints stay bounded under churn and prune against live cells.
        for idx in range(5000):
            cell = _make_cell(idx).model_copy(update={"id": f"cell-ephemeral-{idx}"})
            controller._update_cell_ephemeral_hints(
                cell,
                CapacityStatus.HEALTHY,
                {"interruption_notice": {"kind": "spot", "index": idx}},
                f"http://192.0.2.{(idx % 250) + 1}:8090",
            )
        assert isinstance(controller._agent_observed_cells, set)
        assert len(controller._cell_head_ips) <= 4096
        assert len(controller._cell_interruption_notices) <= 4096
        assert len(controller._agent_observed_cells) <= 4096

        controller._cell_ingress_ports_synced[("cell-ephemeral-0", (8080,))] = 1.0
        await controller._observe_cells_once()
        assert controller._cell_head_ips == {}
        assert controller._cell_interruption_notices == {}
        assert controller._agent_observed_cells == set()
        assert controller._cell_ingress_ports_synced == {}

        # Explicit delete_cell clears ephemeral hints for the deleted cell immediately.
        cell_del = _make_cell(900)
        async with repo.transaction() as tx:
            await tx.put_cell(cell_del)
        controller._update_cell_ephemeral_hints(
            cell_del,
            CapacityStatus.HEALTHY,
            {"interruption_notice": {"kind": "spot"}},
            "http://192.0.2.99:8090",
        )
        controller._cell_ingress_ports_synced[(cell_del.id, (8080,))] = 2.0
        assert service.get_cell_head_ip(cell_del.id) == "192.0.2.99"

        await controller.delete_cell(_fleet_admin(), cell_del.id, idempotency_key="del-cell-900")
        assert cell_del.id not in controller._cell_head_ips
        assert cell_del.id not in controller._cell_interruption_notices
        assert cell_del.id not in controller._agent_observed_cells
        assert all(k[0] != cell_del.id for k in controller._cell_ingress_ports_synced)
        assert service.get_cell_head_ip(cell_del.id) is None
    finally:
        await controller.close()
