# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible persistence hot-path benchmark for Eyvan.

Measures in isolated child processes:
1. Cold ``import eyvan.records`` latency, RSS, and tracemalloc footprint.
2. ``SqlAlchemyRepository`` (SQLite WAL) at 1k and 10k rows per table:
   - Full-table ``list_workloads``, ``list_cells``, ``list_leases`` decode latency.
   - Indexed/filtered ``list_workloads(state=...)`` latency.
   - Single-write commit latency (read + update + commit).
   - Bulk transaction write throughput (500 rows per transaction).
   - Process RSS and tracemalloc peak memory.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
import typing as tp
from datetime import timedelta
from pathlib import Path
from statistics import mean


def _current_rss_mib() -> float:
    """Return current process RSS in MiB (macOS and Linux)."""

    statm = Path("/proc/self/statm")
    if statm.exists():
        parts = statm.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            return (int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    return _max_rss_mib()


def _max_rss_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024.0


def _percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[idx]


def _summarize_ms(samples: list[float]) -> dict[str, tp.Any]:
    return {
        "count": len(samples),
        "min_ms": round(min(samples), 3) if samples else 0.0,
        "p50_ms": round(_percentile(samples, 0.50), 3),
        "p95_ms": round(_percentile(samples, 0.95), 3),
        "p99_ms": round(_percentile(samples, 0.99), 3),
        "mean_ms": round(mean(samples), 3) if samples else 0.0,
    }


def _probe_records_import() -> dict[str, tp.Any]:
    gc.collect()
    rss_before = _current_rss_mib()
    tracemalloc.start()
    started = time.perf_counter()
    import eyvan.records  # noqa: F401

    import_ms = (time.perf_counter() - started) * 1000.0
    tm_curr, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    rss_after = _current_rss_mib()
    return {
        "import_ms": round(import_ms, 2),
        "rss_before_mib": round(rss_before, 2),
        "rss_after_mib": round(rss_after, 2),
        "rss_delta_mib": round(rss_after - rss_before, 2),
        "max_rss_mib": round(_max_rss_mib(), 2),
        "tracemalloc_current_mib": round(tm_curr / (1024 * 1024), 2),
        "tracemalloc_peak_mib": round(tm_peak / (1024 * 1024), 2),
    }


async def _measure_sqlite_scale(
    row_count: int,
    *,
    list_iters: int,
    commit_iters: int,
    bulk_batch: int,
    bulk_iters: int,
) -> dict[str, tp.Any]:
    from eyvan.records import (
        CellRecord,
        CellState,
        CommandExecution,
        LeaseRecord,
        LeaseState,
        OrganizationRecord,
        ProjectRecord,
        ResourceGang,
        ResourceVector,
        WorkloadDefinition,
        WorkloadRecord,
        WorkloadState,
        utcnow,
    )
    from eyvan.server.persistence.sqlalchemy import (
        SqlAlchemyRepository,
        create_schema,
        create_sqlite_async_engine,
    )

    now = utcnow()
    sample_meta = {f"bench_k_{i:02d}": f"value-{i:02d}-" + ("x" * 24) for i in range(8)}
    active_count = max(1, row_count // 10)

    cells = [
        CellRecord(
            id=f"cell-{i:05d}",
            provider="synthetic",
            region="us-central2",
            state=CellState.READY if i < active_count else CellState.DELETED,
            capacity={"cpu": 8.0, "memory_gib": 32.0},
            allocatable={"cpu": 8.0, "memory_gib": 32.0},
            endpoint=f"http://192.0.2.{(i % 200) + 1}:8443",
            created_at=now - timedelta(hours=2),
            updated_at=now - timedelta(minutes=5),
        )
        for i in range(row_count)
    ]
    workloads = [
        WorkloadRecord(
            id=f"wl-{i:05d}",
            org_id="bench-org",
            project_id="bench-proj",
            created_by="bench",
            spec=WorkloadDefinition(
                name=f"job-{i:05d}",
                execution=CommandExecution(command=f"python train.py --step={i}"),
                metadata=sample_meta,
            ),
            state=(
                WorkloadState.RUNNING
                if i < active_count
                else (WorkloadState.SUCCEEDED if i % 2 == 0 else WorkloadState.FAILED)
            ),
            lease_id=f"lease-{i:05d}" if i < active_count else None,
            lease_ids=(f"lease-{i:05d}",) if i < active_count else (),
            created_at=now - timedelta(hours=1, seconds=row_count - i),
            updated_at=now - timedelta(seconds=row_count - i),
        )
        for i in range(row_count)
    ]
    leases = [
        LeaseRecord(
            id=f"lease-{i:05d}",
            workload_id=f"wl-{i:05d}",
            cell_id=f"cell-{i % active_count:05d}",
            org_id="bench-org",
            project_id="bench-proj",
            resources=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1)),
            fencing_token=f"fence-{i:05d}",
            state=LeaseState.ACTIVE if i < active_count else LeaseState.RELEASED,
            created_at=now - timedelta(hours=1, seconds=row_count - i),
            updated_at=now - timedelta(seconds=row_count - i),
            expires_at=now + timedelta(hours=1),
        )
        for i in range(row_count)
    ]

    with tempfile.TemporaryDirectory(prefix=f"eyvan-pers-bench-{row_count}-") as tmp:
        db_path = Path(tmp) / "control-plane.sqlite3"
        engine = create_sqlite_async_engine(db_path)
        await create_schema(engine)
        repo = SqlAlchemyRepository(engine)
        await repo.open()

        try:
            tracemalloc.start()

            # 1. Initial seed in chunked bulk transactions.
            seed_started = time.perf_counter()
            async with repo.transaction() as tx:
                await tx.put_organization(OrganizationRecord(id="bench-org", owner="bench", created_by="bench"))
                await tx.put_project(
                    ProjectRecord(org_id="bench-org", id="bench-proj", owner="bench", created_by="bench")
                )
            chunk = 500
            for offset in range(0, row_count, chunk):
                async with repo.transaction() as tx:
                    for item in cells[offset : offset + chunk]:
                        await tx.put_cell(item)
                    for item in workloads[offset : offset + chunk]:
                        await tx.put_workload(item)
                    for item in leases[offset : offset + chunk]:
                        await tx.put_lease(item)
            seed_ms = (time.perf_counter() - seed_started) * 1000.0
            total_seeded_rows = row_count * 3

            # Drop in-memory seed lists so RSS reflects decode working set cleanly.
            sample_bulk_workloads = workloads[:bulk_batch]
            del cells, workloads, leases
            gc.collect()
            rss_after_seed = _current_rss_mib()

            # 2a. Cold (cache-cleared) full-table decode latency for workloads, cells, leases.
            cache = getattr(repo, "_decode_cache", None)
            if cache is not None:
                cache.clear()
            t0 = time.perf_counter()
            async with repo.transaction() as tx:
                assert len(await tx.list_workloads()) == row_count
            wl_cold_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            async with repo.transaction() as tx:
                assert len(await tx.list_cells()) == row_count
            cell_cold_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            async with repo.transaction() as tx:
                assert len(await tx.list_leases()) == row_count
            lease_cold_ms = (time.perf_counter() - t0) * 1000.0

            # 2b. Steady-state full-table decode latency for workloads, cells, leases.
            wl_samples: list[float] = []
            wl_filtered_samples: list[float] = []
            cell_samples: list[float] = []
            lease_samples: list[float] = []
            for _ in range(list_iters):
                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    got_wl = await tx.list_workloads()
                wl_samples.append((time.perf_counter() - t0) * 1000.0)
                assert len(got_wl) == row_count

                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    got_wl_running = await tx.list_workloads(state=WorkloadState.RUNNING)
                wl_filtered_samples.append((time.perf_counter() - t0) * 1000.0)
                assert len(got_wl_running) == active_count

                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    got_cells = await tx.list_cells()
                cell_samples.append((time.perf_counter() - t0) * 1000.0)
                assert len(got_cells) == row_count

                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    got_leases = await tx.list_leases()
                lease_samples.append((time.perf_counter() - t0) * 1000.0)
                assert len(got_leases) == row_count

            # 3. Single-write commit latency (get + update + commit).
            commit_samples: list[float] = []
            for i in range(commit_iters):
                wl_id = f"wl-{i % active_count:05d}"
                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    rec = await tx.get_workload(wl_id)
                    assert rec is not None
                    await tx.put_workload(rec.model_copy(update={"updated_at": utcnow()}))
                commit_samples.append((time.perf_counter() - t0) * 1000.0)

            # 4. Bulk transaction write throughput (update bulk_batch existing workloads per tx).
            bulk_samples: list[float] = []
            actual_bulk = len(sample_bulk_workloads)
            for iter_idx in range(bulk_iters):
                updated_batch = [
                    w.model_copy(update={"updated_at": now + timedelta(seconds=iter_idx + 1)})
                    for w in sample_bulk_workloads
                ]
                t0 = time.perf_counter()
                async with repo.transaction() as tx:
                    for item in updated_batch:
                        await tx.put_workload(item)
                bulk_samples.append((time.perf_counter() - t0) * 1000.0)

            tm_curr, tm_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            gc.collect()
            rss_end = _current_rss_mib()
            db_bytes = sum(p.stat().st_size for p in Path(tmp).iterdir() if p.is_file())
        finally:
            await repo.close()
            await engine.dispose()

    bulk_mean_s = (mean(bulk_samples) / 1000.0) if bulk_samples else 1.0
    wl_p50_s = (_percentile(wl_samples, 0.50) / 1000.0) or 1e-9
    cell_p50_s = (_percentile(cell_samples, 0.50) / 1000.0) or 1e-9
    lease_p50_s = (_percentile(lease_samples, 0.50) / 1000.0) or 1e-9
    return {
        "rows_per_table": row_count,
        "seed_total_rows": total_seeded_rows,
        "seed_ms": round(seed_ms, 2),
        "seed_rows_per_sec": round(total_seeded_rows / (seed_ms / 1000.0), 1),
        "list_workloads_cold_ms": round(wl_cold_ms, 3),
        "list_cells_cold_ms": round(cell_cold_ms, 3),
        "list_leases_cold_ms": round(lease_cold_ms, 3),
        "list_workloads": {**_summarize_ms(wl_samples), "rows_per_sec_p50": round(row_count / wl_p50_s, 1)},
        "list_workloads_running": _summarize_ms(wl_filtered_samples),
        "list_cells": {**_summarize_ms(cell_samples), "rows_per_sec_p50": round(row_count / cell_p50_s, 1)},
        "list_leases": {**_summarize_ms(lease_samples), "rows_per_sec_p50": round(row_count / lease_p50_s, 1)},
        "single_write_commit": {
            **_summarize_ms(commit_samples),
            "commits_per_sec_mean": round(1000.0 / mean(commit_samples), 1) if commit_samples else 0.0,
        },
        "bulk_tx_write": {
            "batch_rows": actual_bulk,
            **_summarize_ms(bulk_samples),
            "rows_per_sec_mean": round(actual_bulk / bulk_mean_s, 1),
        },
        "rss_after_seed_mib": round(rss_after_seed, 2),
        "rss_end_mib": round(rss_end, 2),
        "max_rss_mib": round(_max_rss_mib(), 2),
        "tracemalloc_current_mib": round(tm_curr / (1024 * 1024), 2),
        "tracemalloc_peak_mib": round(tm_peak / (1024 * 1024), 2),
        "db_disk_mib": round(db_bytes / (1024 * 1024), 2),
    }


def _run_child(mode: str, extra_args: list[str]) -> dict[str, tp.Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child-mode", mode, *extra_args]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Eyvan persistence hot paths.")
    parser.add_argument("--child-mode", choices=("import_records", "sqlite_scale"), default=None)
    parser.add_argument("--rows", default="1000,10000", help="Comma-separated row counts per table.")
    parser.add_argument("--scale-rows", type=int, default=1000)
    parser.add_argument("--list-iters", type=int, default=5)
    parser.add_argument("--commit-iters", type=int, default=100)
    parser.add_argument("--bulk-batch", type=int, default=500)
    parser.add_argument("--bulk-iters", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.child_mode == "import_records":
        print(json.dumps(_probe_records_import()))
        return 0
    if args.child_mode == "sqlite_scale":
        result = asyncio.run(
            _measure_sqlite_scale(
                args.scale_rows,
                list_iters=args.list_iters,
                commit_iters=args.commit_iters,
                bulk_batch=args.bulk_batch,
                bulk_iters=args.bulk_iters,
            )
        )
        print(json.dumps(result))
        return 0

    scales = [int(item.strip()) for item in args.rows.split(",") if item.strip()]
    report: dict[str, tp.Any] = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "import_records": _run_child("import_records", []),
        "sqlite_scales": {},
    }
    for count in scales:
        report["sqlite_scales"][str(count)] = _run_child(
            "sqlite_scale",
            [
                "--scale-rows",
                str(count),
                "--list-iters",
                str(args.list_iters),
                "--commit-iters",
                str(args.commit_iters),
                "--bulk-batch",
                str(min(args.bulk_batch, count)),
                "--bulk-iters",
                str(args.bulk_iters),
            ],
        )

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
