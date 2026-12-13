# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible benchmark for Eyvan controller cycles and ControlPlaneService throughput.

Measures:
1. Full leader reconciliation cycle latency (``_run_leader_phases``) at 100 and 500
   cells/workloads/leases with both fast mock agents (0 ms RTT) and simulated
   20 ms agent RTT, plus exact per-cycle repository ``list_*`` and transaction counts.
2. Multi-aggregate outbox delivery (``dispatch_outbox_once``) with simulated agent RTT.
3. ``CoreSchedulingService.schedule()`` throughput on empty-pending and active-pending
   500-cell snapshots.
4. ``ControlPlaneService`` submission and terminal settlement throughput plus
   ``tracemalloc`` memory churn.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import math
import platform
import sys
import time
import tracemalloc
import typing as tp
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean

from eyvan._internal.build_identity import build_identity
from eyvan.capacity.drivers.base import CapacityStatus, ExecutionWorkloadStatus
from eyvan.config import EyvanSettings
from eyvan.records import (
    BudgetRecord,
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    OrganizationRecord,
    PolicyRecord,
    Principal,
    ProjectRecord,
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
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.scheduling import CoreSchedulingService
from eyvan.worker.agent.models import AgentObservation, WorkloadObservation


def _percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[idx]


def _summarize_ms(samples: list[float]) -> dict[str, tp.Any]:
    return {
        "count": len(samples),
        "p50_ms": round(_percentile(samples, 0.50), 3),
        "p95_ms": round(_percentile(samples, 0.95), 3),
        "mean_ms": round(mean(samples), 3) if samples else 0.0,
        "min_ms": round(min(samples), 3) if samples else 0.0,
        "max_ms": round(max(samples), 3) if samples else 0.0,
    }


class _CountingSessionProxy:
    """Proxy around a RepositorySession recording every list/get/put call."""

    def __init__(self, inner: tp.Any, counts: Counter[str]) -> None:
        self._inner = inner
        self._counts = counts

    def __getattr__(self, name: str) -> tp.Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr
        if name.startswith("list_") or name.startswith("get_") or name.startswith("put_"):

            async def _wrapped(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
                self._counts[name] += 1
                return await attr(*args, **kwargs)

            return _wrapped
        return attr


class _CountingRepository:
    """Transparent Repository wrapper that counts transactions and DB scans."""

    def __init__(self, inner: InMemoryRepository) -> None:
        self._inner = inner
        self.counts: Counter[str] = Counter()

    def reset_counts(self) -> None:
        self.counts.clear()

    @asynccontextmanager
    async def transaction(self) -> tp.AsyncIterator[tp.Any]:
        self.counts["transaction"] += 1
        async with self._inner.transaction() as tx:
            yield _CountingSessionProxy(tx, self.counts)

    @asynccontextmanager
    async def snapshot(self) -> tp.AsyncIterator[tp.Any]:
        self.counts["snapshot"] += 1
        snap = getattr(self._inner, "snapshot", None)
        ctx = snap() if snap is not None else self._inner.transaction()
        async with ctx as tx:
            yield _CountingSessionProxy(tx, self.counts)

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._inner, name)


class _BenchmarkAgent:
    """Deterministic mock cell agent with optional simulated network RTT."""

    def __init__(self, *, rtt_s: float = 0.0) -> None:
        self.rtt_s = rtt_s
        self.reconcile_calls = 0
        self.workload_calls = 0
        self.submit_calls = 0

    def _sleep(self) -> None:
        if self.rtt_s > 0.0:
            time.sleep(self.rtt_s)

    def reconcile(self, cell_id: str, request: tp.Any) -> AgentObservation:
        self._sleep()
        self.reconcile_calls += 1
        return AgentObservation(
            cell_id=cell_id,
            state=CapacityStatus.HEALTHY,
            generation=request.mutation.generation,
        )

    def workload(self, cell_id: str, remote_id: str) -> WorkloadObservation:
        del cell_id
        self._sleep()
        self.workload_calls += 1
        return WorkloadObservation(remote_id=remote_id, status=ExecutionWorkloadStatus.RUNNING)

    def submit(self, cell_id: str, request: tp.Any) -> WorkloadObservation:
        del cell_id
        self._sleep()
        self.submit_calls += 1
        return WorkloadObservation(
            remote_id=request.spec["submission_id"],
            status=ExecutionWorkloadStatus.RUNNING,
        )

    def build(self) -> tp.Any:
        self._sleep()
        return build_identity()

    def worker_builds(self, cell_id: str) -> list[dict[str, tp.Any]]:
        del cell_id
        self._sleep()
        return []

    def inventory(self) -> list[dict[str, tp.Any]]:
        self._sleep()
        return []


def _admin_principal() -> Principal:
    return Principal(subject="bench-admin", grants=(RoleGrant(role=Role.FLEET_ADMIN),))


async def _seed_fleet(
    repo: _CountingRepository,
    *,
    scale: int,
    running_ratio: float = 0.6,
    pending_ratio: float = 0.2,
) -> None:
    """Seed ``scale`` cells, ``scale`` workloads (running/pending/succeeded), and active leases."""

    now = utcnow()
    running_count = int(scale * running_ratio)
    pending_count = int(scale * pending_ratio)

    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="bench-org", owner="bench", created_by="bench"))
        await tx.put_project(ProjectRecord(org_id="bench-org", id="bench-proj", owner="bench", created_by="bench"))
        await tx.put_budget(
            BudgetRecord(
                org_id="bench-org",
                project_id="bench-proj",
                limit=1_000_000.0,
                hard_limit=True,
                updated_by="bench",
            )
        )
        await tx.put_quota(
            QuotaRecord(
                org_id="bench-org",
                project_id="bench-proj",
                limits=ResourceVector(cpu=scale * 8.0, memory_gib=scale * 32.0),
                updated_by="bench",
            )
        )
        await tx.put_policy(PolicyRecord(org_id="bench-org", project_id="bench-proj", updated_by="bench"))

        for idx in range(scale):
            cell_id = f"cell-{idx:04d}"
            await tx.put_cell(
                CellRecord(
                    id=cell_id,
                    provider="synthetic",
                    region="us-central1",
                    zone="us-central1-a",
                    state=CellState.READY,
                    capacity=ResourceVector(cpu=8.0, memory_gib=32.0),
                    allocatable=ResourceVector(cpu=8.0, memory_gib=32.0),
                    executor="eyvan-native",
                    endpoint=f"http://192.0.2.{(idx % 200) + 1}:{8400 + (idx // 200)}",
                    unit_prices={"cpu": 0.5, "memory_gib": 0.05},
                    created_at=now - timedelta(hours=2),
                    updated_at=now - timedelta(minutes=5),
                    last_heartbeat_at=now - timedelta(minutes=5),
                )
            )

        for idx in range(scale):
            wl_id = f"wl-{idx:04d}"
            is_running = idx < running_count
            is_pending = running_count <= idx < running_count + pending_count
            if is_running:
                state = WorkloadState.RUNNING
                lease_id = f"lease-{idx:04d}"
                remote_id = f"remote-{idx:04d}"
            elif is_pending:
                state = WorkloadState.PENDING
                lease_id = None
                remote_id = None
            else:
                state = WorkloadState.SUCCEEDED
                lease_id = None
                remote_id = f"remote-{idx:04d}"

            spec = WorkloadDefinition(
                name=f"bench-job-{idx:04d}",
                execution=CommandExecution(command=f"echo bench-{idx:04d}"),
                gang=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=4.0, memory_gib=16.0)),
                # Constrain pending workloads to an unavailable label so they stay pending
                # across repeated benchmark iterations while still traversing full scheduling.
                required_labels={"tier": "wait-queue"} if is_pending else {},
            )
            await tx.put_workload(
                WorkloadRecord(
                    id=wl_id,
                    org_id="bench-org",
                    project_id="bench-proj",
                    created_by="bench",
                    spec=spec,
                    state=state,
                    lease_id=lease_id,
                    lease_ids=(lease_id,) if lease_id is not None else (),
                    remote_id=remote_id,
                    created_at=now - timedelta(minutes=30),
                    updated_at=now - timedelta(minutes=1),
                )
            )
            if is_running and lease_id is not None:
                await tx.put_lease(
                    LeaseRecord(
                        id=lease_id,
                        workload_id=wl_id,
                        cell_id=f"cell-{idx:04d}",
                        cell_generation=1,
                        org_id="bench-org",
                        project_id="bench-proj",
                        resources=spec.gang,
                        hourly_cost=2.8,
                        reserved_cost=2.8,
                        fencing_token=f"fence-{idx:04d}",
                        state=LeaseState.ACTIVE,
                        created_at=now - timedelta(minutes=30),
                        updated_at=now - timedelta(minutes=1),
                        expires_at=now + timedelta(hours=2),
                    )
                )


async def benchmark_leader_cycle(
    *,
    scale: int,
    rtt_ms: float,
    iterations: int,
) -> dict[str, tp.Any]:
    """Measure full leader reconciliation cycle latency and DB scan counts."""

    inner_repo = InMemoryRepository()
    repo = _CountingRepository(inner_repo)
    await _seed_fleet(repo, scale=scale)
    scheduler = CoreSchedulingService(use_native=False)
    service = ControlPlaneService(tp.cast(tp.Any, repo), scheduler=scheduler)
    agent = _BenchmarkAgent(rtt_s=rtt_ms / 1000.0)
    settings = EyvanSettings(
        controller_enabled=False,
        # Keep scheduler_interval_s=0 so synchronous cycle waits complete all
        # observations rather than deferring slow probes into background tasks,
        # and run every foreground phase (service, inference, billing, staging,
        # grants) on each pass while disabling off-cycle background tasks.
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
    )
    controller = EyvanController(
        tp.cast(tp.Any, repo),
        service,
        settings=settings,
        agent_factory=lambda _cell: tp.cast(tp.Any, agent),
    )

    # Silence noisy controller warnings during benchmark timing runs.
    logging.getLogger("eyvan.server.controller").setLevel(logging.CRITICAL)

    # Warm-up pass
    skip_bg = {"collect-artifacts": 1e12, "mark-superseded": 1e12}
    await controller._run_leader_phases(now=0.0, due=dict(skip_bg))

    cycle_ms: list[float] = []
    observe_cells_ms: list[float] = []
    observe_workloads_ms: list[float] = []
    schedule_ms: list[float] = []
    last_db_counts: dict[str, int] = {}

    try:
        for _ in range(iterations):
            repo.reset_counts()
            t0 = time.perf_counter()
            await controller._run_leader_phases(now=0.0, due=dict(skip_bg))
            elapsed = (time.perf_counter() - t0) * 1000.0
            cycle_ms.append(elapsed)
            last_db_counts = dict(repo.counts)

        # Focused phase breakdown (1 sample for RTT, iterations for fast)
        phase_samples = 1 if rtt_ms > 0 else iterations
        for _ in range(phase_samples):
            t0 = time.perf_counter()
            await controller._observe_cells_once()
            t1 = time.perf_counter()
            await controller.observe_workloads_once()
            t2 = time.perf_counter()
            await controller.reconcile_once()
            t3 = time.perf_counter()
            observe_cells_ms.append((t1 - t0) * 1000.0)
            observe_workloads_ms.append((t2 - t1) * 1000.0)
            schedule_ms.append((t3 - t2) * 1000.0)
    finally:
        await controller.close()

    total_list_calls = sum(v for k, v in last_db_counts.items() if k.startswith("list_"))
    return {
        "scale": scale,
        "rtt_ms": rtt_ms,
        "leader_cycle": _summarize_ms(cycle_ms),
        "phase_breakdown": {
            "observe_cells": _summarize_ms(observe_cells_ms),
            "observe_workloads": _summarize_ms(observe_workloads_ms),
            "schedule": _summarize_ms(schedule_ms),
        },
        "db_counts_per_cycle": {
            "transactions": last_db_counts.get("transaction", 0),
            "snapshots": last_db_counts.get("snapshot", 0),
            "total_list_calls": total_list_calls,
            "list_cells": last_db_counts.get("list_cells", 0),
            "list_workloads": last_db_counts.get("list_workloads", 0),
            "list_leases": last_db_counts.get("list_leases", 0),
            "list_capacity_pools": last_db_counts.get("list_capacity_pools", 0),
            "list_policies": last_db_counts.get("list_policies", 0),
            "list_budgets": last_db_counts.get("list_budgets", 0),
            "list_quotas": last_db_counts.get("list_quotas", 0),
        },
        "agent_calls_total": {
            "reconcile": agent.reconcile_calls,
            "workload": agent.workload_calls,
        },
    }


async def benchmark_scheduling_service(*, scale: int = 500, iterations: int = 20) -> dict[str, tp.Any]:
    """Measure CoreSchedulingService.schedule() with 0 pending vs active pending workloads."""

    repo = _CountingRepository(InMemoryRepository())
    await _seed_fleet(repo, scale=scale, running_ratio=0.6, pending_ratio=0.1)
    async with repo.transaction() as tx:
        workloads = await tx.list_workloads()
        cells = await tx.list_cells()
        leases = await tx.list_leases()
        budgets = await tx.list_budgets()
        quotas = await tx.list_quotas()
        policies = await tx.list_policies()

    no_pending = [w for w in workloads if w.state is not WorkloadState.PENDING]
    scheduler = CoreSchedulingService(use_native=False)

    empty_samples: list[float] = []
    active_samples: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        scheduler.schedule(
            no_pending,
            cells,
            leases=leases,
            budgets=budgets,
            quotas=quotas,
            policies=policies,
        )
        t1 = time.perf_counter()
        scheduler.schedule(
            workloads,
            cells,
            leases=leases,
            budgets=budgets,
            quotas=quotas,
            policies=policies,
        )
        t2 = time.perf_counter()
        empty_samples.append((t1 - t0) * 1000.0)
        active_samples.append((t2 - t1) * 1000.0)

    return {
        "scale": scale,
        "zero_pending": _summarize_ms(empty_samples),
        "active_pending": _summarize_ms(active_samples),
    }


async def benchmark_service_throughput(*, count: int = 200) -> dict[str, tp.Any]:
    """Measure ControlPlaneService submission and settlement throughput + memory churn."""

    repo = InMemoryRepository()
    service = ControlPlaneService(repo)
    admin = _admin_principal()
    now = utcnow()

    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="bench-org", owner="bench", created_by="bench"))
        await tx.put_project(ProjectRecord(org_id="bench-org", id="bench-proj", owner="bench", created_by="bench"))
        await tx.put_budget(
            BudgetRecord(
                org_id="bench-org",
                project_id="bench-proj",
                limit=1_000_000.0,
                hard_limit=True,
                updated_by="bench",
            )
        )
        await tx.put_cell(
            CellRecord(
                id="cell-bench-0",
                provider="synthetic",
                region="us-central1",
                state=CellState.READY,
                capacity=ResourceVector(cpu=float(count * 2), memory_gib=float(count * 8)),
                allocatable=ResourceVector(cpu=float(count * 2), memory_gib=float(count * 8)),
                executor="kubernetes",
                unit_prices={"cpu": 0.5, "memory_gib": 0.05},
            )
        )

    gc.collect()
    tracemalloc.start()

    submit_ms: list[float] = []
    submitted: list[WorkloadRecord] = []
    t_sub_start = time.perf_counter()
    for idx in range(count):
        spec = WorkloadDefinition(
            name=f"svc-job-{idx:04d}",
            execution=CommandExecution(command=f"echo {idx}"),
            gang=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1.0, memory_gib=2.0)),
            required_executor="kubernetes",
        )
        t0 = time.perf_counter()
        record, _replayed = await service.submit_workload(
            admin,
            org_id="bench-org",
            project_id="bench-proj",
            spec=spec,
            idempotency_key=f"submit-bench-{idx:04d}",
        )
        submit_ms.append((time.perf_counter() - t0) * 1000.0)
        submitted.append(record)
    sub_total_s = time.perf_counter() - t_sub_start

    settle_ms: list[float] = []
    t_settle_start = time.perf_counter()
    for idx, wl in enumerate(submitted):
        lease = LeaseRecord(
            id=f"lease-svc-{idx:04d}",
            workload_id=wl.id,
            cell_id="cell-bench-0",
            cell_generation=1,
            org_id="bench-org",
            project_id="bench-proj",
            resources=wl.spec.gang,
            hourly_cost=0.6,
            reserved_cost=0.6,
            fencing_token=f"fence-svc-{idx:04d}",
            state=LeaseState.PENDING,
            expires_at=now + timedelta(hours=1),
        )
        t0 = time.perf_counter()
        await service.create_lease(admin, lease, idempotency_key=f"lease-bench-{idx:04d}")
        await service.transition_workload(
            admin,
            wl.id,
            WorkloadState.DISPATCHING,
            expected_generation=wl.generation,
            expected_lease_id=lease.id,
        )
        await service.transition_workload(
            admin,
            wl.id,
            WorkloadState.RUNNING,
            remote_id=f"remote-svc-{idx:04d}",
            expected_generation=wl.generation,
            expected_lease_id=lease.id,
        )
        await service.settle_terminal_workload(
            admin,
            wl.id,
            WorkloadState.SUCCEEDED,
            expected_generation=wl.generation,
            expected_lease_id=lease.id,
        )
        settle_ms.append((time.perf_counter() - t0) * 1000.0)
    settle_total_s = time.perf_counter() - t_settle_start

    tm_current, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "count": count,
        "submit": {
            **_summarize_ms(submit_ms),
            "throughput_ops_s": round(count / max(sub_total_s, 1e-6), 2),
        },
        "lease_and_settle": {
            **_summarize_ms(settle_ms),
            "throughput_ops_s": round(count / max(settle_total_s, 1e-6), 2),
        },
        "memory": {
            "tracemalloc_current_mib": round(tm_current / (1024 * 1024), 3),
            "tracemalloc_peak_mib": round(tm_peak / (1024 * 1024), 3),
        },
    }


async def run_all(
    *,
    scales: list[int],
    rtt_ms: float,
    fast_iterations: int,
    rtt_iterations: int,
    service_count: int,
) -> dict[str, tp.Any]:
    cycles: dict[str, tp.Any] = {}
    for scale in scales:
        cycles[f"scale_{scale}_rtt_0ms"] = await benchmark_leader_cycle(
            scale=scale,
            rtt_ms=0.0,
            iterations=fast_iterations,
        )
        cycles[f"scale_{scale}_rtt_{int(rtt_ms)}ms"] = await benchmark_leader_cycle(
            scale=scale,
            rtt_ms=rtt_ms,
            iterations=rtt_iterations if scale <= 100 else 1,
        )

    scheduling = await benchmark_scheduling_service(scale=max(scales), iterations=20)
    service_bench = await benchmark_service_throughput(count=service_count)
    return {
        "schema": "eyvan.controller-cycle-benchmark.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "leader_cycles": cycles,
        "core_scheduling_service": scheduling,
        "control_plane_service": service_bench,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=int, nargs="+", default=[100, 500], help="Fleet scales (cells/workloads).")
    parser.add_argument("--rtt-ms", type=float, default=20.0, help="Simulated agent network RTT in ms.")
    parser.add_argument("--fast-iterations", type=int, default=3, help="Recorded fast-agent leader cycles.")
    parser.add_argument("--rtt-iterations", type=int, default=2, help="Recorded RTT-agent leader cycles (scale<=100).")
    parser.add_argument("--service-count", type=int, default=200, help="Workloads for service throughput benchmark.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = asyncio.run(
        run_all(
            scales=args.scales,
            rtt_ms=args.rtt_ms,
            fast_iterations=args.fast_iterations,
            rtt_iterations=args.rtt_iterations,
            service_count=args.service_count,
        )
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
