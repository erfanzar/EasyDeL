# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Benchmark 1k and 10k-cell reconciliation: SQLite snapshot vs Scheduler CPU vs commit.

Breaks down end-to-end reconciliation latency into:
1. SQLite WAL snapshot read (`SqlAlchemyRepository` over `sqlite+aiosqlite`)
2. Persisted record -> domain object conversion (`to_core_cell` / `to_core_workload`)
3. Pure scheduler CPU (`eyvan.domain.scheduler.Scheduler` vs optional PyO3 `eyvancore`)
4. SQLite WAL placement commit (`put_lease` + `put_workload`)

Also runs the pure-domain ordinary + elastic scenario (matching ``benchmark_scheduler.py``)
side-by-side for Python vs ``eyvancore`` and asserts exact decision equality on every sample.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.machinery
import importlib.util
import json
import math
import platform
import secrets
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine

from eyvan.domain import (
    CapacityCell,
    CapacityClass,
    PlacementMode,
    ResourceGang,
    ResourceVector,
    Scheduler,
    WorkerResourceScope,
    WorkloadIdentity,
    WorkloadSpec,
)
from eyvan.domain._fast_scheduler import (
    FastScheduler,
    eyvancore_version,
    is_eyvancore_available,
)
from eyvan.records import (
    CapacityClass as ApiCapacityClass,
)
from eyvan.records import (
    CellRecord,
    CellState,
    CommandExecution,
    LeaseRecord,
    LeaseState,
    ResourceHours,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.records import (
    ResourceGang as ApiResourceGang,
)
from eyvan.records import (
    ResourceVector as ApiResourceVector,
)
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository
from eyvan.server.persistence.sqlalchemy_models import Base
from eyvan.server.service.scheduling import to_core_cell, to_core_workload


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _summarize(samples: list[float]) -> dict[str, object]:
    return {
        "samples_ms": [round(v, 4) for v in samples],
        "p50_ms": round(_percentile(samples, 0.50), 4),
        "p99_ms": round(_percentile(samples, 0.99), 4),
        "mean_ms": round(sum(samples) / len(samples), 4),
    }


def _domain_cells(cell_count: int) -> tuple[CapacityCell, ...]:
    return tuple(
        CapacityCell(
            f"cell-{index:06d}",
            ResourceVector(cpu=1 + index % 3),
            CapacityClass.SPOT,
            worker_count=1 + index % 3,
            exclusive_workloads=True,
            unit_prices=ResourceVector(cpu=1),
        )
        for index in range(cell_count)
    )


def _record_cells(cell_count: int) -> list[CellRecord]:
    cells: list[CellRecord] = []
    for index in range(cell_count):
        width = 1 + index % 3
        cells.append(
            CellRecord(
                id=f"cell-{index:06d}",
                provider="gcp",
                capacity_backend="gcp-tpu",
                provider_project="example-benchmark-project",
                region="us-central1",
                zone="us-central1-a",
                accelerator_type="v5p-8",
                state=CellState.READY,
                capacity=ApiResourceVector(cpu=width, memory_gib=width * 4),
                allocatable=ApiResourceVector(cpu=width, memory_gib=width * 4),
                capacity_class=ApiCapacityClass.SPOT,
                executor="eyvan-native",
                worker_count=width,
                provider_options=({"node_count": width, "node_prefix": f"bench-{index:06d}"} if width > 1 else {}),
                unit_prices={"cpu": 1.0},
            )
        )
    return cells


def _record_workloads() -> list[WorkloadRecord]:
    records: list[WorkloadRecord] = []
    for index in range(4):
        spec = WorkloadDefinition(
            name=f"bench-ord-{index}",
            execution=CommandExecution(command="true"),
            gang=ApiResourceGang(replicas=1, per_replica=ApiResourceVector(cpu=1, memory_gib=4)),
            capacity_class=ApiCapacityClass.SPOT,
            worker_count=1,
        )
        records.append(
            WorkloadRecord(
                id=f"wl-ord-{index}",
                org_id="benchmark",
                project_id="project",
                spec=spec,
                state=WorkloadState.PENDING,
                created_by="runner",
            )
        )
    return records


def benchmark_pure_domain(cell_count: int, iterations: int) -> dict[str, object]:
    """Compare pure Python Scheduler vs eyvancore on the benchmark_scheduler.py workload."""

    identity = WorkloadIdentity("benchmark", "project", "runner")
    gang = (ResourceGang("workers", 1, ResourceVector(cpu=1)),)
    ordinary = tuple(WorkloadSpec(f"workload-{index}", identity, gang) for index in range(4))
    workers = min(32, cell_count)
    elastic = WorkloadSpec(
        "elastic",
        identity,
        gang,
        worker_count=workers,
        worker_resource_scope=WorkerResourceScope.PER_WORKER,
        placement=PlacementMode.ELASTIC,
    )

    py_scheduler = Scheduler()
    native_available = is_eyvancore_available()
    rs_scheduler = FastScheduler(use_native=True) if native_available else None

    py_ord_ms: list[float] = []
    py_el_ms: list[float] = []
    rs_ord_ms: list[float] = []
    rs_el_ms: list[float] = []
    snap_ms: list[float] = []

    for iteration in range(iterations + 1):
        t0 = perf_counter()
        cells = _domain_cells(cell_count)
        t1 = perf_counter()
        py_ord = py_scheduler.schedule(ordinary, cells)
        t2 = perf_counter()
        py_el = py_scheduler.schedule((elastic,), cells)
        t3 = perf_counter()

        if py_ord.infeasibilities or len(py_ord.placements) != len(ordinary):
            raise RuntimeError("ordinary benchmark failed to place all workloads")
        if py_el.infeasibilities or len(py_el.placements) != 1:
            raise RuntimeError("elastic benchmark failed to place workload")

        if rs_scheduler is not None:
            t4 = perf_counter()
            rs_ord = rs_scheduler.schedule(ordinary, cells)
            t5 = perf_counter()
            rs_el = rs_scheduler.schedule((elastic,), cells)
            t6 = perf_counter()
            if rs_ord != py_ord:
                raise RuntimeError("eyvancore ordinary result diverged from Python Scheduler")
            if rs_el != py_el:
                raise RuntimeError("eyvancore elastic result diverged from Python Scheduler")
        else:
            t4 = t5 = t6 = t3

        if iteration > 0:
            snap_ms.append((t1 - t0) * 1000.0)
            py_ord_ms.append((t2 - t1) * 1000.0)
            py_el_ms.append((t3 - t2) * 1000.0)
            if rs_scheduler is not None:
                rs_ord_ms.append((t5 - t4) * 1000.0)
                rs_el_ms.append((t6 - t5) * 1000.0)

    out: dict[str, object] = {
        "domain_snapshot": _summarize(snap_ms),
        "python_ordinary": _summarize(py_ord_ms),
        "python_elastic": _summarize(py_el_ms),
        "parity_verified": native_available,
    }
    if rs_scheduler is not None:
        py_ord_p50 = _percentile(py_ord_ms, 0.50)
        rs_ord_p50 = _percentile(rs_ord_ms, 0.50)
        py_el_p50 = _percentile(py_el_ms, 0.50)
        rs_el_p50 = _percentile(rs_el_ms, 0.50)
        out["eyvancore_ordinary"] = _summarize(rs_ord_ms)
        out["eyvancore_elastic"] = _summarize(rs_el_ms)
        out["ordinary_speedup_p50_x"] = round(py_ord_p50 / max(rs_ord_p50, 1e-6), 2)
        out["elastic_speedup_p50_x"] = round(py_el_p50 / max(rs_el_p50, 1e-6), 2)
    return out


async def benchmark_sqlite_reconcile_split(cell_count: int, iterations: int) -> dict[str, object]:
    """Measure SQLite WAL snapshot vs conversion vs Python/Rust Scheduler vs commit."""

    native_available = is_eyvancore_available()
    py_scheduler = Scheduler()
    rs_scheduler = FastScheduler(use_native=True) if native_available else None

    with tempfile.TemporaryDirectory(prefix="eyvan-reconcile-bench-") as tmpdir:
        db_path = Path(tmpdir) / "control-plane.sqlite3"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

        @event.listens_for(engine.sync_engine, "connect")
        def _configure_sqlite(dbapi_conn, _conn_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
            cursor.execute("PRAGMA busy_timeout = 30000")
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.execute("PRAGMA cache_size = -16000")
            cursor.execute("PRAGMA temp_store = MEMORY")
            cursor.close()

        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

            repo = SqlAlchemyRepository(engine=engine)
            cells = _record_cells(cell_count)
            workloads = _record_workloads()

            # Seed cells and pending workloads in one transaction.
            async with repo.transaction() as tx:
                for cell in cells:
                    await tx.put_cell(cell)
                for workload in workloads:
                    await tx.put_workload(workload)

            db_snapshot_ms: list[float] = []
            convert_ms: list[float] = []
            py_sched_ms: list[float] = []
            rs_sched_ms: list[float] = []
            db_commit_ms: list[float] = []
            total_py_ms: list[float] = []
            total_rs_ms: list[float] = []

            for iteration in range(iterations + 1):
                # Phase 1: SQLite WAL snapshot read (mirroring ControlPlaneService.schedule_once)
                t0 = perf_counter()
                async with repo.transaction() as tx:
                    snap_workloads = [
                        w
                        for w in await tx.list_workloads()
                        if w.state is not WorkloadState.PENDING or w.preemption_id is None
                    ]
                    snap_cells = [c for c in await tx.list_cells() if c.state is not CellState.DELETED]
                    snap_leases = await tx.list_leases()
                    _ = await tx.list_budgets()
                    _ = await tx.list_quotas()
                    snap_policies = await tx.list_policies()
                t1 = perf_counter()

                # Phase 2: Record -> domain conversion (mirroring CoreSchedulingService.schedule)
                pending = [w for w in snap_workloads if w.state is WorkloadState.PENDING and w.schedulable]
                policy_by_scope = {(p.org_id, p.project_id): p for p in snap_policies}
                core_workloads = [to_core_workload(w, policy_by_scope.get((w.org_id, w.project_id))) for w in pending]
                core_cells = [to_core_cell(c) for c in snap_cells]
                t2 = perf_counter()

                # Phase 3a: Pure Python Scheduler.schedule()
                py_result = py_scheduler.schedule(core_workloads, core_cells)
                t3 = perf_counter()
                if len(py_result.placements) != len(workloads):
                    raise RuntimeError(
                        f"expected {len(workloads)} placements, got {len(py_result.placements)} "
                        f"(leases={len(snap_leases)})"
                    )

                # Phase 3b: Optional Rust eyvancore FastScheduler.schedule()
                if rs_scheduler is not None:
                    t3b = perf_counter()
                    rs_result = rs_scheduler.schedule(core_workloads, core_cells)
                    t4 = perf_counter()
                    if rs_result != py_result:
                        raise RuntimeError("eyvancore diverged from Python Scheduler in reconcile split")
                else:
                    t3b = t4 = t3

                # Phase 4: SQLite WAL commit (mirroring _ControllerScheduling._commit_placement)
                now = utcnow()
                wl_by_id = {w.id: w for w in pending}
                committed_lease_ids: list[str] = []
                t5 = perf_counter()
                async with repo.transaction() as tx:
                    for decision in py_result.placements:
                        w = wl_by_id[decision.workload_id]
                        lease = decision.lease
                        lease_id = f"{lease.lease_id}-i{iteration}"
                        committed_lease_ids.append(lease_id)
                        await tx.put_lease(
                            LeaseRecord(
                                id=lease_id,
                                workload_id=w.id,
                                cell_id=lease.cell_id,
                                cell_generation=1,
                                org_id=w.org_id,
                                project_id=w.project_id,
                                state=LeaseState.ACTIVE,
                                resources=w.spec.gang,
                                hourly_cost=float(lease.hourly_cost),
                                reserved_cost=float(lease.reserved_cost),
                                resource_hours_reserved=ResourceHours(
                                    cpu=float(lease.resource_hours_reserved.get("cpu")),
                                ),
                                generation=w.generation,
                                fencing_token=secrets.token_urlsafe(16),
                                expires_at=now + timedelta(minutes=5),
                            )
                        )
                        await tx.put_workload(
                            w.model_copy(
                                update={
                                    "state": WorkloadState.LEASED,
                                    "lease_id": lease_id,
                                    "updated_at": now,
                                }
                            )
                        )
                t6 = perf_counter()

                # Reset test leases & workloads back to PENDING outside timed region.
                async with repo.transaction() as tx:
                    for lease_id in committed_lease_ids:
                        existing = await tx.get_lease(lease_id)
                        if existing is not None:
                            await tx.put_lease(existing.model_copy(update={"state": LeaseState.RELEASED}))
                    for w in workloads:
                        await tx.put_workload(w)

                if iteration > 0:
                    snap = (t1 - t0) * 1000.0
                    conv = (t2 - t1) * 1000.0
                    py_s = (t3 - t2) * 1000.0
                    rs_s = (t4 - t3b) * 1000.0 if rs_scheduler is not None else 0.0
                    commit = (t6 - t5) * 1000.0

                    db_snapshot_ms.append(snap)
                    convert_ms.append(conv)
                    py_sched_ms.append(py_s)
                    if rs_scheduler is not None:
                        rs_sched_ms.append(rs_s)
                    db_commit_ms.append(commit)
                    total_py_ms.append(snap + conv + py_s + commit)
                    if rs_scheduler is not None:
                        total_rs_ms.append(snap + conv + rs_s + commit)
        finally:
            await engine.dispose()

    py_sched_p50 = _percentile(py_sched_ms, 0.50)
    total_py_p50 = _percentile(total_py_ms, 0.50)
    py_share_pct = round((py_sched_p50 / max(total_py_p50, 1e-6)) * 100.0, 2)

    result: dict[str, object] = {
        "db_snapshot": _summarize(db_snapshot_ms),
        "record_conversion": _summarize(convert_ms),
        "schedule_python": _summarize(py_sched_ms),
        "db_commit": _summarize(db_commit_ms),
        "total_reconcile_python": _summarize(total_py_ms),
        "python_scheduler_share_of_reconcile_p50_pct": py_share_pct,
        "phase5_cpu_gt_30pct_gate_triggered": py_share_pct > 30.0,
    }
    if rs_scheduler is not None:
        rs_sched_p50 = _percentile(rs_sched_ms, 0.50)
        total_rs_p50 = _percentile(total_rs_ms, 0.50)
        result["schedule_eyvancore"] = _summarize(rs_sched_ms)
        result["total_reconcile_eyvancore"] = _summarize(total_rs_ms)
        result["eyvancore_scheduler_share_of_reconcile_p50_pct"] = round(
            (rs_sched_p50 / max(total_rs_p50, 1e-6)) * 100.0, 2
        )
        result["scheduler_speedup_p50_x"] = round(py_sched_p50 / max(rs_sched_p50, 1e-6), 2)
    return result


async def run_suite(cell_counts: list[int], iterations: int) -> dict[str, object]:
    scales: dict[str, object] = {}
    for cell_count in cell_counts:
        pure_domain = benchmark_pure_domain(cell_count, iterations)
        reconcile_split = await benchmark_sqlite_reconcile_split(cell_count, iterations)
        scales[str(cell_count)] = {
            "cells": cell_count,
            "iterations": iterations,
            "pure_domain": pure_domain,
            "sqlite_wal_reconcile_split": reconcile_split,
        }
    return {
        "schema": "eyvan.reconcile-split-benchmark.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "eyvancore_available": is_eyvancore_available(),
        "eyvancore_version": eyvancore_version(),
        "scales": scales,
    }


def _ensure_workspace_eyvancore_loaded() -> None:
    """Load a workspace-built ``eyvancore`` cdylib when the wheel is not installed."""

    if is_eyvancore_available():
        return
    eyvan_root = Path(__file__).resolve().parents[1]
    rust_dir = eyvan_root / "rust"
    pkg_dir = rust_dir / "crates" / "eyvancore" / "eyvancore"
    init_py = pkg_dir / "__init__.py"
    if not init_py.is_file():
        return
    target_dirs = (
        rust_dir / "target" / "release",
        rust_dir / "crates" / "eyvancore" / "target" / "release",
        rust_dir / "target" / "debug",
        rust_dir / "crates" / "eyvancore" / "target" / "debug",
    )
    cdylib: Path | None = None
    for target_dir in target_dirs:
        for filename in ("libeyvancore.dylib", "libeyvancore.so", "eyvancore.pyd", "eyvancore.dll"):
            candidate = target_dir / filename
            if candidate.is_file():
                cdylib = candidate
                break
        if cdylib is not None:
            break
    if cdylib is None:
        return
    ext_loader = importlib.machinery.ExtensionFileLoader("eyvancore._native", str(cdylib))
    ext_spec = importlib.util.spec_from_loader("eyvancore._native", ext_loader)
    pkg_spec = importlib.util.spec_from_file_location(
        "eyvancore",
        str(init_py),
        submodule_search_locations=[str(pkg_dir)],
    )
    if ext_spec is None or pkg_spec is None or pkg_spec.loader is None:
        return
    ext_mod = importlib.util.module_from_spec(ext_spec)
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    try:
        ext_loader.exec_module(ext_mod)
        sys.modules["eyvancore._native"] = ext_mod
        sys.modules["eyvancore"] = pkg_mod
        pkg_spec.loader.exec_module(pkg_mod)
    except Exception:
        sys.modules.pop("eyvancore._native", None)
        sys.modules.pop("eyvancore", None)


def main() -> int:
    _ensure_workspace_eyvancore_loaded()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cells",
        type=int,
        nargs="+",
        default=[1000, 10000],
        help="Cell counts to benchmark (default: 1000 10000).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Recorded iterations per scale after 1 warm-up pass (default: 5).",
    )
    parser.add_argument("--output", type=Path, help="Optional path to write JSON receipt.")
    args = parser.parse_args()

    if any(c < 12 or c > 100_000 for c in args.cells):
        parser.error("each --cells value must be in 12..100000")
    if not 1 <= args.iterations <= 200:
        parser.error("--iterations must be in 1..200")

    report = asyncio.run(run_suite(args.cells, args.iterations))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
