# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible benchmark suite for Eyvan capacity planning, autoscale, quota, routing, and scheduling.

Measures pure-Python hot paths without network, database, or cloud provider traffic:
- ``capacity_planning_100`` / ``capacity_planning_1000``: ``CapacitySimulation.build``,
  ``demand(race_width=3)``, and ``CapacityPlanner.plan`` across 100 and 1,000 pools/workloads.
- ``autoscale_compile``: zone autoscale compilation, profile resolution, hardware catalog lookup,
  and Kueue cluster-capacity sizing advice.
- ``quota_resolution``: GCP TPU quota catalog resolution and Cloud Monitoring usage page parsing.
- ``inference_router_1k``: canonical prefix extraction, chunk hashing, ``PrefixLocalityIndex``
  lookup/update, and ``rank_replicas`` across 1,000 requests and 16 replicas.
- ``scheduler_1k_cells``: pure-Python ``Scheduler.schedule`` across 1,000 cells (ordinary,
  elastic packing, and budgeted preemption/scoring).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from eyvan.capacity.autoscale import (
    DEFAULT_TPU_PROFILES,
    AutoscaleZoneRequest,
    ClusterCapacityPolicy,
    QuotaSnapshot,
    advise_launch,
    generate_zone_autoscale_config,
    render_autoscale_yaml,
    tpu_profile_from_accelerator_type,
)
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.planning import (
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    CapacityPlanner,
    CapacitySimulation,
)
from eyvan.capacity.providers.gcp.quota_discovery import GcpTpuQuotaDiscovery
from eyvan.capacity.providers.gcp.quota_usage import TpuQuotaUsage, _parse_usage_page
from eyvan.capacity.providers.kubernetes.kueue import (
    ClusterCapacityReading,
    ClusterCapacityState,
    ClusterQueueCapacity,
    FlavorHeadroom,
)
from eyvan.domain import (
    Budget,
    CapacityCell,
    CapacityClass,
    CapacityLease,
    IdentityScope,
    PlacementMode,
    PriorityBand,
    ResourceGang,
    ResourceVector,
    Scheduler,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain.inference_router import (
    PrefixLocalityIndex,
    ReplicaRoutingCandidate,
    compute_prefix_chunk_hashes,
    extract_canonical_prefix,
    rank_replicas,
)
from eyvan.domain.models import PlacementDecision, PlacementScore, SchedulingResult
from eyvan.records import (
    CapacityPoolRecord,
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.records import (
    ResourceGang as ApiResourceGang,
)
from eyvan.records import (
    ResourceVector as ApiResourceVector,
)

_NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _stats(samples: list[float]) -> dict[str, object]:
    return {
        "samples_ms": [round(v, 4) for v in samples],
        "mean_ms": round(statistics.fmean(samples), 4),
        "p50_ms": round(_percentile(samples, 0.50), 4),
        "p95_ms": round(_percentile(samples, 0.95), 4),
        "p99_ms": round(_percentile(samples, 0.99), 4),
    }


def _build_planning_fixture(
    scale: int,
) -> tuple[
    tuple[CapacityPoolRecord, ...],
    tuple[CellRecord, ...],
    tuple[WorkloadRecord, ...],
    tuple[LeaseRecord, ...],
]:
    pools: list[CapacityPoolRecord] = []
    cells: list[CellRecord] = []
    workloads: list[WorkloadRecord] = []
    leases: list[LeaseRecord] = []

    for idx in range(scale):
        group_id = f"quota-group-{idx // 10:03d}"
        pool_id = f"bench-fleet/pool-{idx:04d}"
        is_tpu = idx % 2 == 0
        pool = CapacityPoolRecord(
            id=pool_id,
            fleet_name="bench-fleet",
            node_type=f"pool-{idx:04d}",
            provider="gcp" if is_tpu else "kubernetes",
            capacity_backend="gcp-tpu" if is_tpu else "kubernetes",
            provider_project="bench-project-1" if is_tpu else None,
            region=f"us-central{1 + idx % 2}",
            zone=f"us-central{1 + idx % 2}-{chr(ord('a') + idx % 4)}",
            capacity={"cpu": 16, "memory_gib": 64, "tpu": 4} if is_tpu else {"cpu": 16, "memory_gib": 64},
            allocatable={"cpu": 16, "memory_gib": 64, "tpu": 4} if is_tpu else {"cpu": 16, "memory_gib": 64},
            accelerator_type="v5e-4" if is_tpu else None,
            capacity_class="spot",
            executor="eyvan-native",
            agent_endpoint="http://127.0.0.1:8090",
            min_cells=0,
            initial_cells=0,
            max_cells=16,
            quota_group=group_id if is_tpu else None,
            quota_limit=128 if is_tpu else None,
            quota_units_per_cell=4 if is_tpu else None,
            initialized_at=_NOW - timedelta(hours=1),
        )
        pools.append(pool)

        # Two cells per pool: one READY and one REGISTERING or DELETED tombstone
        c_ready = pool.make_cell(f"cell-ready-{idx:04d}", worker_count=1).model_copy(
            update={"state": CellState.READY, "created_at": _NOW - timedelta(minutes=20)}
        )
        c_second = pool.make_cell(f"cell-extra-{idx:04d}", worker_count=2 if is_tpu else 1).model_copy(
            update={
                "state": CellState.REGISTERING if idx % 3 != 0 else CellState.DELETED,
                "created_at": _NOW - timedelta(minutes=5),
                "provider_phase_started_at": _NOW - timedelta(minutes=2),
            }
        )
        cells.extend((c_ready, c_second))
        if idx % 4 == 0:
            leases.append(
                LeaseRecord(
                    id=f"lease-{idx:04d}",
                    workload_id=f"running-wl-{idx:04d}",
                    cell_id=c_ready.id,
                    org_id="org-bench",
                    project_id="proj-bench",
                    resources=ApiResourceGang(
                        replicas=1,
                        per_replica=ApiResourceVector(cpu=4, memory_gib=16, tpu=4 if is_tpu else 0),
                    ),
                    fencing_token=f"fence-{idx:04d}",
                    state=LeaseState.ACTIVE,
                    expires_at=_NOW + timedelta(hours=1),
                    created_at=_NOW - timedelta(minutes=15),
                )
            )

    for idx in range(scale):
        target_pool = pools[idx]
        alt1 = pools[(idx + 2) % scale].id
        alt2 = pools[(idx + 4) % scale].id
        is_tpu = idx % 2 == 0
        is_elastic = is_tpu and idx % 6 == 0
        is_generic = idx % 10 == 9
        labels: dict[str, str] = {}
        if not is_generic:
            labels[POOL_LABEL] = target_pool.id
            labels[POOL_ALTERNATES_LABEL] = f"{alt1},{alt2}"
        worker_count = (4 if is_elastic else (2 if idx % 4 == 0 else 1)) if is_tpu else 1
        spec = WorkloadDefinition(
            name=f"wl-{idx:04d}",
            execution=CommandExecution(command="python3 -c pass"),
            gang=ApiResourceGang(
                replicas=1,
                per_replica=ApiResourceVector(cpu=4, memory_gib=16, tpu=4 if is_tpu else 0),
            ),
            provider=("gcp" if is_tpu else "kubernetes") if worker_count > 1 else None,
            required_executor="eyvan-native" if worker_count > 1 else None,
            worker_count=worker_count,
            worker_resource_scope=(WorkerResourceScope.PER_WORKER if is_elastic else WorkerResourceScope.ATOMIC_CELL),
            placement=PlacementMode.ELASTIC if is_elastic else PlacementMode.ATOMIC,
            required_labels=labels,
        )
        workloads.append(
            WorkloadRecord(
                id=f"wl-{idx:04d}",
                org_id="org-bench",
                project_id="proj-bench",
                created_by="bench-user",
                spec=spec,
                state=WorkloadState.PENDING,
                created_at=_NOW - timedelta(minutes=10),
            )
        )

    return tuple(pools), tuple(cells), tuple(workloads), tuple(leases)


def _synthetic_scheduling_result(
    sim: CapacitySimulation,
    workloads: tuple[WorkloadRecord, ...],
) -> SchedulingResult:
    """Build deterministic placements across virtual cells so demand() and plan() exercise full load."""

    placements: list[PlacementDecision] = []
    # Pair every virtual cell with its corresponding workload round-robin.
    wl_ids = [w.id for w in workloads]
    idx = 0
    for cell_id, width in sim.virtual_worker_count_by_cell_id.items():
        wl_id = wl_ids[idx % len(wl_ids)]
        idx += 1
        lease = CapacityLease(
            lease_id=f"bench-lease-{idx:06d}",
            workload_id=wl_id,
            cell_id=cell_id,
            identity=WorkloadIdentity("org-bench", "proj-bench", "bench-user"),
            resources=ResourceVector(cpu=Decimal(4 * width)),
            priority_band=PriorityBand.BATCH,
        )
        placements.append(
            PlacementDecision(
                workload_id=wl_id,
                lease=lease,
                score=PlacementScore(
                    preferred_cell_rank=0,
                    preferred_label_misses=0,
                    route_priority=0,
                    capacity_class_rank=0,
                    startup_latency_seconds=0,
                    cost_unknown=True,
                    estimated_cost=Decimal(0),
                    fractional_waste=Decimal(0),
                    cell_id=cell_id,
                ),
            )
        )
    return SchedulingResult(
        placements=tuple(placements),
        preemptions=(),
        infeasibilities=(),
        considered_order=tuple(wl_ids),
    )


def bench_capacity_planning(scale: int, iterations: int) -> dict[str, object]:
    pools, cells, workloads, leases = _build_planning_fixture(scale)
    cells_by_pool: dict[str, list[CellRecord]] = {p.id: [] for p in pools}
    for cell in cells:
        if cell.pool_id in cells_by_pool:
            cells_by_pool[cell.pool_id].append(cell)

    samples: list[float] = []
    last_planned = 0
    for iteration in range(iterations + 1):
        t0 = perf_counter()
        sim = CapacitySimulation.build(pools, cells, workloads, leases, _NOW)
        result = _synthetic_scheduling_result(sim, workloads)
        demand = sim.demand(pools, leases, result, workloads=workloads, now=_NOW, race_width=3)
        planner = CapacityPlanner(pools, cells_by_pool, _NOW)
        plans = planner.plan(demand)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        last_planned = len(plans)
        if last_planned != scale:
            raise RuntimeError(f"expected {scale} pool plans, got {last_planned}")
        if iteration > 0:
            samples.append(elapsed_ms)
    return {"scale": scale, "planned_pools": last_planned, **_stats(samples)}


def bench_autoscale_compile(iterations: int) -> dict[str, object]:
    profiles = DEFAULT_TPU_PROFILES[:6]
    zones = tuple(f"us-central{1 + i % 2}-{chr(ord('a') + i % 4)}" for i in range(25))
    reading = ClusterCapacityReading(
        queue=ClusterQueueCapacity(
            cluster_queue="cq-bench",
            state=ClusterCapacityState.OBSERVED,
            headroom=(
                FlavorHeadroom(flavor="default", resource="cpu", nominal_quota=256.0, reserved=64.0, exact=True),
                FlavorHeadroom(
                    flavor="default",
                    resource="memory",
                    nominal_quota=1024.0 * 1024**3,
                    reserved=256.0 * 1024**3,
                    exact=True,
                ),
                FlavorHeadroom(
                    flavor="default",
                    resource="nvidia.com/gpu",
                    nominal_quota=32.0,
                    reserved=8.0,
                    exact=True,
                ),
            ),
        ),
        observed_at=_NOW - timedelta(seconds=10),
    )
    policy = ClusterCapacityPolicy(enabled=True, max_observation_age_s=60.0)
    kueue_req = {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "2"}
    accel_names = ("v4-8", "v5e-4", "v5e-16", "v5p-16", "v5p-32", "v6e-4", "v6e-8", "v6e-16")

    samples: list[float] = []
    compiled_total = 0
    for iteration in range(iterations + 1):
        t0 = perf_counter()
        count = 0
        for zone in zones:
            req = AutoscaleZoneRequest(
                project="bench-project-1",
                zone=zone,
                profiles=profiles,
                fleet_prefix="bench",
                min_workers=0,
                max_workers=16,
            )
            quotas = tuple(
                QuotaSnapshot(
                    zone=zone,
                    accelerator_type=p.accelerator_type,
                    generation=p.generation,
                    quota_tpus=512,
                    available_tpus=256,
                    preemptible=True,
                    source_metric=f"tpu.googleapis.com/tpu-{p.generation}-preemptible",
                )
                for p in profiles
            )
            cfg = generate_zone_autoscale_config(req, quotas=quotas)
            yaml_text = render_autoscale_yaml(cfg)
            if not yaml_text:
                raise RuntimeError("empty rendered yaml")
            count += 1
        for _ in range(200):
            advice = advise_launch(8, reading, kueue_req, policy=policy, now=_NOW)
            if not advice.applied or advice.allowed_cells != 8:
                raise RuntimeError("unexpected kueue advice")
        for _ in range(60):
            for name in accel_names:
                _ = shape_for(name)
                _ = tpu_profile_from_accelerator_type(name)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        compiled_total = count
        if iteration > 0:
            samples.append(elapsed_ms)
    return {"zones_compiled": compiled_total, **_stats(samples)}


def bench_quota_resolution(iterations: int) -> dict[str, object]:
    metric = "tpu.googleapis.com/tpu-v6e-preemptible"
    usage_doc = {
        "timeSeries": [
            {
                "metric": {
                    "type": "serviceruntime.googleapis.com/quota/allocation/usage",
                    "labels": {"quota_metric": metric},
                },
                "resource": {
                    "type": "consumer_quota",
                    "labels": {
                        "service": "tpu.googleapis.com",
                        "project_id": "bench-project-1",
                        "location": f"us-east{1 + idx % 5}-{chr(ord('a') + idx % 4)}",
                    },
                },
                "points": [
                    {
                        "interval": {"endTime": f"2026-01-15T11:{p:02d}:00Z"},
                        "value": {"int64Value": str((idx + p) * 4)},
                    }
                    for p in range(5)
                ],
            }
            for idx in range(400)
        ]
    }
    raw_quota_rows = [
        {
            "metric": f"tpu.googleapis.com/tpu-{gen}-preemptible",
            "quotaId": f"Tpu{gen.upper()}PreemptiblePerZone",
            "dimensionsInfos": [
                {
                    "dimensions": {"zone": f"us-east{1 + z % 5}-{chr(ord('a') + z % 4)}"},
                    "details": {"value": str(128 + z * 8)},
                }
                for z in range(20)
            ],
        }
        for gen in ("v4", "v5e", "v5litepod", "v5p", "v6e")
    ]
    zones_by_accel = {
        f"us-east{1 + z % 5}-{chr(ord('a') + z % 4)}": ("v5e-4", "v5e-16", "v5p-16", "v6e-4", "v6e-8") for z in range(20)
    }

    class _StubCatalog:
        def types_for_zones(self, project: str, zones: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
            return {z: zones_by_accel.get(z, ()) for z in zones}

    class _StubQuotaCatalog:
        def limits(self, project: str) -> list[dict[str, object]]:
            return raw_quota_rows

    class _StubUsage:
        def discover(self, *, project: str, metrics: object) -> tuple[TpuQuotaUsage, ...]:
            return tuple(
                TpuQuotaUsage(
                    metric=m,
                    location=z,
                    used_quota_units=16,
                    observed_at=_NOW,
                )
                for m in metrics
                for z in zones_by_accel
            )

    samples: list[float] = []
    parsed_count = 0
    discovered_count = 0
    for iteration in range(iterations + 1):
        t0 = perf_counter()
        records = _parse_usage_page(usage_doc, project="bench-project-1", metric=metric)
        discovery = GcpTpuQuotaDiscovery(
            usage_discovery=_StubUsage(),
            catalog=_StubCatalog(),
            quota_catalog=_StubQuotaCatalog(),
        )
        found = discovery.discover(project="bench-project-1", preemptible=True)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        parsed_count = len(records)
        discovered_count = len(found)
        if parsed_count != 400 or discovered_count == 0:
            raise RuntimeError(f"unexpected quota result: parsed={parsed_count}, discovered={discovered_count}")
        if iteration > 0:
            samples.append(elapsed_ms)
    return {"series_parsed": parsed_count, "quotas_discovered": discovered_count, **_stats(samples)}


def bench_inference_router_1k(iterations: int) -> dict[str, object]:
    num_replicas = 16
    replica_ids = tuple(f"replica-{i:02d}" for i in range(num_replicas))
    candidates = tuple(
        ReplicaRoutingCandidate(
            replica_id=rid,
            endpoint_url=f"http://127.0.0.1:{9000 + i}",
            is_preemption_warn=(i == num_replicas - 1),
            running_requests=i % 8,
            waiting_requests=i % 3,
            router_inflight=i % 6,
            capacity_seqs=32,
            kv_cache_utilization=0.15 + (i % 7) * 0.11,
            ttft_ms_ewma=80.0 + i * 12.5,
        )
        for i, rid in enumerate(replica_ids)
    )
    shared_sys = "You are a helpful coding assistant. " * 40
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "parameters": {"type": "object"}}} for i in range(4)]
    payloads = [
        {
            "system": shared_sys + f"tenant-group-{i % 12}",
            "tools": tools,
            "messages": [
                {"role": "user", "content": f"Shared context block {i % 32}. " * 25 + f"Unique request {i}."},
            ],
        }
        for i in range(1000)
    ]

    samples: list[float] = []
    for iteration in range(iterations + 1):
        index = PrefixLocalityIndex(ttl_s=300.0, max_entries=50_000)
        now = 1_700_000_000.0
        t0 = perf_counter()
        routed = 0
        for i, payload in enumerate(payloads):
            prefix = extract_canonical_prefix(payload)
            hashes = compute_prefix_chunk_hashes(prefix)
            hits = index.match_fractions(hashes, replica_ids, now=now + i * 0.01)
            ranked = rank_replicas(candidates, prefix_hits=hits, tie_break_seed=i)
            winner = ranked[0].replica_id
            index.record_route(hashes, winner, now=now + i * 0.01)
            routed += 1
        elapsed_ms = (perf_counter() - t0) * 1000.0
        if routed != 1000:
            raise RuntimeError("expected 1000 routed requests")
        if iteration > 0:
            samples.append(elapsed_ms)
    return {"requests": 1000, "replicas": num_replicas, **_stats(samples)}


def bench_scheduler_1k_cells(iterations: int) -> dict[str, object]:
    cell_count = 1000
    cells = tuple(
        CapacityCell(
            f"cell-{i:06d}",
            ResourceVector(cpu=Decimal(8 * (1 + i % 3)), memory_gib=Decimal(32 * (1 + i % 3)), tpu=Decimal(4)),
            CapacityClass.SPOT if i % 4 != 0 else CapacityClass.ON_DEMAND,
            worker_count=1 + i % 3,
            exclusive_workloads=(i % 2 == 0),
            unit_prices=ResourceVector(cpu=Decimal("0.05"), memory_gib=Decimal("0.01"), tpu=Decimal("1.20")),
        )
        for i in range(cell_count)
    )
    identities = tuple(WorkloadIdentity("org-bench", f"proj-{i % 4}", f"user-{i % 8}") for i in range(16))
    ordinary = tuple(
        WorkloadSpec(
            f"ord-{i:03d}",
            identities[i % len(identities)],
            (ResourceGang("workers", 1, ResourceVector(cpu=Decimal(8), memory_gib=Decimal(32), tpu=Decimal(4))),),
            priority=PriorityBand.INTERACTIVE if i % 3 == 0 else PriorityBand.BATCH,
        )
        for i in range(16)
    )
    elastic = WorkloadSpec(
        "elastic-32",
        identities[0],
        (ResourceGang("workers", 1, ResourceVector(cpu=Decimal(8), memory_gib=Decimal(32), tpu=Decimal(4))),),
        worker_count=32,
        worker_resource_scope=WorkerResourceScope.PER_WORKER,
        placement=PlacementMode.ELASTIC,
    )
    budgets = tuple(
        Budget(
            scope=IdentityScope(tenant_id="org-bench", project_id=f"proj-{i}"),
            limit=Decimal("100000"),
            spent=Decimal("100"),
        )
        for i in range(4)
    )
    scheduler = Scheduler()
    samples: list[float] = []
    for iteration in range(iterations + 1):
        t0 = perf_counter()
        res_ord = scheduler.schedule(ordinary, cells, budgets=budgets)
        res_el = scheduler.schedule((elastic,), cells, budgets=budgets)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        if res_ord.infeasibilities or len(res_ord.placements) != len(ordinary):
            raise RuntimeError("ordinary scheduler benchmark failed to place all workloads")
        if res_el.infeasibilities or len(res_el.placements) != 1:
            raise RuntimeError("elastic scheduler benchmark failed to place workload")
        if iteration > 0:
            samples.append(elapsed_ms)
    return {"cells": cell_count, "ordinary_workloads": len(ordinary), "elastic_workers": 32, **_stats(samples)}


def run_all(*, iterations: int, large_iterations: int) -> dict[str, object]:
    return {
        "schema": "eyvan.capacity-planning-benchmark.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "benchmarks": {
            "capacity_planning_100": bench_capacity_planning(100, iterations),
            "capacity_planning_1000": bench_capacity_planning(1000, large_iterations),
            "autoscale_compile": bench_autoscale_compile(iterations),
            "quota_resolution": bench_quota_resolution(iterations),
            "inference_router_1k": bench_inference_router_1k(iterations),
            "scheduler_1k_cells": bench_scheduler_1k_cells(iterations),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--large-iterations", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_all(iterations=args.iterations, large_iterations=args.large_iterations)
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
