# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible control-plane RAM, commit latency, tick, and proxy benchmark.

Compares the legacy ``LocalJsonRepository`` against the Phase 1 default
``LocalSqliteRepository`` (SQLite WAL) in isolated child processes so RSS and
peak memory measurements are never contaminated across backends.

Also measures:
- Cold import RSS and lazy ``assistant_knowledge`` catalog loading.
- Post-``create_app()`` RSS with deferred OpenAPI materialization and bounded
  asyncio executor threads.
- Single-write commit latency (p50/p95/p99) and controller steady-state tick
  latency over a mixed active + terminal workload corpus.
- Steady-state ``InferenceRouterRuntime`` DB read/write counts per request.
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
import threading
import time
import tracemalloc
import typing as tp
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean


def _current_rss_mib() -> float:
    """Return current process RSS in MiB (macOS and Linux)."""

    statm = Path("/proc/self/statm")
    if statm.exists():
        parts = statm.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            pages = int(parts[1])
            return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
        ).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    return _max_rss_mib()


def _max_rss_mib() -> float:
    """Return high-water process RSS (ru_maxrss) normalized to MiB."""

    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024 * 1024)
    return raw / 1024.0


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
        "p99_ms": round(_percentile(samples, 0.99), 3),
        "mean_ms": round(mean(samples), 3) if samples else 0.0,
        "max_ms": round(max(samples), 3) if samples else 0.0,
    }


def _on_disk_bytes(directory: Path) -> int:
    total = 0
    for item in directory.iterdir():
        if item.is_file():
            total += item.stat().st_size
    return total


def _run_cold_import_probe() -> dict[str, tp.Any]:
    import eyvan.assistant_knowledge as assistant_knowledge
    import eyvan.server.api.app  # noqa: F401

    gc.collect()
    return {
        "rss_mib": round(_current_rss_mib(), 2),
        "max_rss_mib": round(_max_rss_mib(), 2),
        "threads": threading.active_count(),
        "assistant_catalog_loaded": assistant_knowledge.is_catalog_loaded(),
    }


def _run_create_app_probe() -> dict[str, tp.Any]:
    import eyvan.assistant_knowledge as assistant_knowledge
    from eyvan.config import EyvanSettings, RepositoryBackend
    from eyvan.server.api.app import create_app

    with tempfile.TemporaryDirectory(prefix="eyvan-bench-app-") as tmp:
        tmp_path = Path(tmp)
        settings = EyvanSettings(
            repository_backend=RepositoryBackend.LOCAL,
            local_state_path=tmp_path / "control-plane.json",
            artifact_store_uri=str(tmp_path / "artifacts"),
            local_artifact_token_key_path=tmp_path / "artifact.key",
            controller_enabled=False,
        )
        app = create_app(settings=settings)
        gc.collect()
        rss_before = _current_rss_mib()
        openapi_deferred = app.openapi_schema is None
        catalog_loaded = assistant_knowledge.is_catalog_loaded()
        threads_before = threading.active_count()

        async def _enter_lifespan() -> tuple[int, int | None]:
            async with app.router.lifespan_context(app):
                io_exec = getattr(app.state, "io_executor", None)
                max_workers = getattr(io_exec, "_max_workers", None)
                return threading.active_count(), max_workers

        threads_in_lifespan, io_max_workers = asyncio.run(_enter_lifespan())
        gc.collect()
        rss_after_lifespan = _current_rss_mib()

        schema = app.openapi()
        gc.collect()
        rss_after_openapi = _current_rss_mib()
        return {
            "rss_before_openapi_mib": round(rss_before, 2),
            "rss_after_lifespan_mib": round(rss_after_lifespan, 2),
            "rss_after_openapi_mib": round(rss_after_openapi, 2),
            "openapi_delta_mib": round(rss_after_openapi - rss_after_lifespan, 2),
            "openapi_paths": len(schema.get("paths", {})),
            "openapi_deferred": openapi_deferred,
            "assistant_catalog_loaded": catalog_loaded,
            "threads_before_lifespan": threads_before,
            "threads_in_lifespan": threads_in_lifespan,
            "io_executor_max_workers": io_max_workers,
            "max_rss_mib": round(_max_rss_mib(), 2),
        }


async def _measure_storage_backend(
    backend: str,
    *,
    workloads: int,
    active_workloads: int,
    cells: int,
    ticks: int,
    proxy_requests: int,
) -> dict[str, tp.Any]:
    import httpx
    from starlette.requests import Request

    from eyvan.config import EyvanSettings
    from eyvan.identity.inference_keys import (
        InferenceKeySealer,
        hash_inference_api_key,
        inference_api_key_prefix,
    )
    from eyvan.records import (
        AuditEvent,
        CellRecord,
        CellState,
        CommandExecution,
        InferenceAutoscalePolicy,
        InferenceCapacityPolicy,
        InferenceDeploymentRecord,
        InferenceDeploymentState,
        InferenceEngineSpec,
        InferenceReplicaRecord,
        InferenceReplicaState,
        InferenceRouterPolicy,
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
    from eyvan.server.api.inference_proxy import InferenceRouterRuntime
    from eyvan.server.controller import EyvanController
    from eyvan.server.persistence.local import LocalJsonRepository
    from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository
    from eyvan.server.service import ControlPlaneService

    active_count = max(1, min(active_workloads, workloads))
    cell_count = max(active_count, cells)
    deleted_cells = max(1, cell_count // 3)
    live_cells = cell_count - deleted_cells

    with tempfile.TemporaryDirectory(prefix=f"eyvan-bench-{backend}-") as tmp:
        tmp_path = Path(tmp)
        state_path = tmp_path / "control-plane.json"

        repo: tp.Any
        if backend == "local_json":
            repo = LocalJsonRepository(state_path)
        elif backend == "sqlite_wal":
            repo = LocalSqliteRepository(state_path, owns_engine=True)
        else:
            raise ValueError(f"unsupported backend {backend!r}")

        await repo.open()
        service = ControlPlaneService(repo)
        service.inference_sealer = InferenceKeySealer(b"benchmark-key-material-000000000")
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(
                local_state_path=state_path,
                artifact_store_uri=str(tmp_path / "artifacts"),
                controller_enabled=False,
            ),
        )

        tracemalloc.start()
        now = utcnow()
        # Deterministic realistic payload per workload (~2 KB metadata/env/command).
        sample_env = {f"EYVAN_BENCH_VAR_{idx:02d}": f"value-{idx:02d}-" + ("x" * 64) for idx in range(16)}
        sample_labels = {"suite": "phase1-bench", "tier": "synthetic"}

        seed_started = time.perf_counter()
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="bench-org", owner="bench", created_by="bench"))
            await tx.put_project(ProjectRecord(org_id="bench-org", id="bench-proj", owner="bench", created_by="bench"))
            for idx in range(cell_count):
                is_deleted = idx >= live_cells
                await tx.put_cell(
                    CellRecord(
                        id=f"cell-{idx:04d}",
                        provider="synthetic",
                        region="us-central2",
                        state=CellState.DELETED if is_deleted else CellState.READY,
                        capacity={"cpu": 8.0, "memory_gib": 32.0},
                        allocatable={"cpu": 8.0, "memory_gib": 32.0},
                        endpoint=f"http://192.0.2.{(idx % 200) + 1}:8443",
                        created_at=now - timedelta(hours=2),
                        updated_at=now - timedelta(minutes=10),
                    )
                )

            for idx in range(workloads):
                is_active = idx < active_count
                state = (
                    WorkloadState.RUNNING
                    if is_active
                    else (WorkloadState.SUCCEEDED if idx % 2 == 0 else WorkloadState.FAILED)
                )
                wl_id = f"wl-{idx:05d}"
                lease_id = f"lease-{idx:05d}"
                wl = WorkloadRecord(
                    id=wl_id,
                    org_id="bench-org",
                    project_id="bench-proj",
                    created_by="bench",
                    spec=WorkloadDefinition(
                        name=f"job-{idx:05d}",
                        execution=CommandExecution(
                            command=f"python train.py --step-budget={1000 + idx} --tag=bench-{idx:05d}",
                        ),
                        metadata={**sample_labels, **sample_env},
                    ),
                    state=state,
                    lease_id=lease_id if is_active else None,
                    lease_ids=(lease_id,) if is_active else (),
                    created_at=now - timedelta(hours=1, seconds=workloads - idx),
                    updated_at=now - timedelta(seconds=workloads - idx),
                )
                await tx.put_workload(wl)

                cell_id = f"cell-{idx % live_cells:04d}"
                lease = LeaseRecord(
                    id=lease_id,
                    workload_id=wl_id,
                    cell_id=cell_id,
                    org_id="bench-org",
                    project_id="bench-proj",
                    resources=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1)),
                    fencing_token=f"fence-{idx:05d}",
                    state=LeaseState.ACTIVE if is_active else LeaseState.RELEASED,
                    created_at=wl.created_at,
                    updated_at=wl.updated_at,
                    expires_at=now + timedelta(hours=1),
                )
                await tx.put_lease(lease)
                await tx.append_event(
                    AuditEvent(
                        id=f"evt-{idx:05d}",
                        timestamp=wl.updated_at,
                        actor="bench",
                        org_id="bench-org",
                        project_id="bench-proj",
                        entity_type="workload",
                        entity_id=wl_id,
                        action="workload.submitted" if is_active else "workload.completed",
                        payload={"index": idx, "state": state.value},
                    )
                )

            # Seed one active managed inference deployment + ready replica for proxy hot-path test.
            dep_key_plain = "eyv_inf_bench_synthetic_key_0001"
            sealed_key = service.inference_sealer.seal("dep-bench-1", dep_key_plain)
            key_sha = hash_inference_api_key(dep_key_plain)
            dep = InferenceDeploymentRecord(
                id="dep-bench-1",
                org_id="bench-org",
                project_id="bench-proj",
                slug="bench-model",
                name="Benchmark Model",
                owner="bench",
                coordinator_workload_id="wl-00000",
                state=InferenceDeploymentState.ACTIVE,
                desired_replicas=1,
                api_key_sealed=sealed_key,
                api_key_sha256=key_sha,
                api_key_prefix=inference_api_key_prefix(dep_key_plain),
                last_request_at=now,
                engine_spec=InferenceEngineSpec(model="bench/model", served_model_name="bench-model"),
                capacity_policy=InferenceCapacityPolicy(shape="v6e-8", zones=("us-central2-b",)),
                autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=1, max_replicas=2),
                router_policy=InferenceRouterPolicy(),
                created_at=now,
                updated_at=now,
            )
            await tx.put_inference_deployment(dep)
            await tx.put_inference_replica(
                InferenceReplicaRecord(
                    replica_id="rep-bench-1",
                    deployment_id=dep.id,
                    cell_id="cell-0000",
                    state=InferenceReplicaState.READY,
                    endpoint_url="http://192.0.2.1:8000",
                    ready_at=now,
                )
            )
        seed_ms = (time.perf_counter() - seed_started) * 1000.0
        gc.collect()
        seed_rss = _current_rss_mib()

        # 1. Measure single-write commit latency (updating one active workload per commit).
        commit_samples_ms: list[float] = []
        for idx in range(ticks):
            target_id = f"wl-{idx % active_count:05d}"
            started = time.perf_counter()
            async with repo.transaction() as tx:
                wl = await tx.get_workload(target_id)
                assert wl is not None
                await tx.put_workload(wl.model_copy(update={"updated_at": utcnow()}))
            commit_samples_ms.append((time.perf_counter() - started) * 1000.0)

        # 2. Measure controller steady-state tick latency (SQL-filtered phases).
        tick_samples_ms: list[float] = []
        for _ in range(ticks):
            started = time.perf_counter()
            await controller.settle_orphaned_workloads_once()
            await controller.settle_orphaned_leases_once()
            await controller.quarantine_expired_leases_once()
            await controller.release_ready_dag_nodes_once()
            await controller.reconcile_unmanaged_capacity_recoveries_once()
            tick_samples_ms.append((time.perf_counter() - started) * 1000.0)

        # 3. Measure steady-state inference proxy DB traffic (requests 2..N).
        snapshot_reads = 0
        key_reads = 0
        touch_writes = 0
        orig_snapshot = service.get_inference_routing_snapshot
        orig_open_key = service.open_inference_deployment_key_internal
        orig_touch = service.touch_inference_deployment_request

        async def _counted_snapshot(deployment_id: str) -> tp.Any:
            nonlocal snapshot_reads
            snapshot_reads += 1
            return await orig_snapshot(deployment_id)

        async def _counted_open_key(deployment_id: str) -> str:
            nonlocal key_reads
            key_reads += 1
            return await orig_open_key(deployment_id)

        async def _counted_touch(deployment_id: str, *, now: datetime | None = None) -> None:
            nonlocal touch_writes
            touch_writes += 1
            await orig_touch(deployment_id, now=now)

        service.get_inference_routing_snapshot = _counted_snapshot  # type: ignore[method-assign]
        service.open_inference_deployment_key_internal = _counted_open_key  # type: ignore[method-assign]
        service.touch_inference_deployment_request = _counted_touch  # type: ignore[method-assign]

        def _mock_upstream(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"id": "cmpl-bench", "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            )

        router = InferenceRouterRuntime(
            service,
            transport=httpx.MockTransport(_mock_upstream),
            allow_loopback_upstreams=True,
            snapshot_cache_ttl_s=5.0,
            key_cache_ttl_s=30.0,
            touch_debounce_s=30.0,
        )
        payload = {"model": "bench-model", "messages": [{"role": "user", "content": "hello benchmark"}]}
        payload_bytes = json.dumps(payload).encode("utf-8")
        req_scope = {
            "type": "http",
            "method": "POST",
            "path": "/inference/v1/chat/completions",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "scheme": "http",
            "server": ("127.0.0.1", 8000),
            "client": ("127.0.0.1", 50000),
        }
        # One warm-up request, then reset counters for steady-state window.
        warm_resp = await router.route_and_proxy(
            Request(req_scope),
            deployment=dep,
            upstream_path="/v1/chat/completions",
            api_format="openai",
            body_bytes=payload_bytes,
            body_json=payload,
        )
        assert warm_resp.status_code == 200
        snapshot_reads = 0
        key_reads = 0
        touch_writes = 0
        for _ in range(proxy_requests):
            resp = await router.route_and_proxy(
                Request(req_scope),
                deployment=dep,
                upstream_path="/v1/chat/completions",
                api_format="openai",
                body_bytes=payload_bytes,
                body_json=payload,
            )
            assert resp.status_code == 200
        steady_proxy = {
            "requests": proxy_requests,
            "snapshot_db_reads": snapshot_reads,
            "key_db_reads": key_reads,
            "touch_db_writes": touch_writes,
        }
        await router.close()

        gc.collect()
        tm_current, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        steady_rss = _current_rss_mib()
        max_rss = _max_rss_mib()
        disk_bytes = _on_disk_bytes(tmp_path)
        threads = threading.active_count()

        await controller.close()
        await repo.close()

        return {
            "backend": backend,
            "workloads": workloads,
            "active_workloads": active_count,
            "cells": cell_count,
            "ticks": ticks,
            "seed_ms": round(seed_ms, 2),
            "on_disk_bytes": disk_bytes,
            "seed_rss_mib": round(seed_rss, 2),
            "steady_rss_mib": round(steady_rss, 2),
            "max_rss_mib": round(max_rss, 2),
            "tracemalloc_current_mib": round(tm_current / (1024 * 1024), 2),
            "tracemalloc_peak_mib": round(tm_peak / (1024 * 1024), 2),
            "threads": threads,
            "single_write_commit": _summarize_ms(commit_samples_ms),
            "controller_tick": _summarize_ms(tick_samples_ms),
            "inference_proxy_steady_state": steady_proxy,
        }


def _invoke_worker(args_list: list[str]) -> dict[str, tp.Any]:
    script = str(Path(__file__).resolve())
    completed = subprocess.run(
        [sys.executable, script, *args_list],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"benchmark worker failed ({args_list}, rc={completed.returncode}):\n{completed.stderr}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return tp.cast(dict[str, tp.Any], json.loads(lines[-1]))


def _safe_ratio(before: float, after: float) -> float:
    if after <= 0:
        return 0.0
    return round(before / after, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", type=int, default=500, help="Total seeded workloads (active + terminal).")
    parser.add_argument("--active-workloads", type=int, default=10, help="Active RUNNING workloads in the corpus.")
    parser.add_argument("--cells", type=int, default=20, help="Total seeded cells (live + deleted).")
    parser.add_argument("--ticks", type=int, default=50, help="Commit and controller tick samples per backend.")
    parser.add_argument("--proxy-requests", type=int, default=50, help="Steady-state inference proxy requests.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON receipt.")
    parser.add_argument(
        "--worker-mode",
        choices=("cold-import", "create-app", "local_json", "sqlite_wal"),
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.worker_mode == "cold-import":
        print(json.dumps(_run_cold_import_probe()))
        return 0
    if args.worker_mode == "create-app":
        print(json.dumps(_run_create_app_probe()))
        return 0
    if args.worker_mode in {"local_json", "sqlite_wal"}:
        result = asyncio.run(
            _measure_storage_backend(
                args.worker_mode,
                workloads=args.workloads,
                active_workloads=args.active_workloads,
                cells=args.cells,
                ticks=args.ticks,
                proxy_requests=args.proxy_requests,
            )
        )
        print(json.dumps(result))
        return 0

    common = [
        "--workloads",
        str(args.workloads),
        "--active-workloads",
        str(args.active_workloads),
        "--cells",
        str(args.cells),
        "--ticks",
        str(args.ticks),
        "--proxy-requests",
        str(args.proxy_requests),
    ]
    cold_import = _invoke_worker(["--worker-mode", "cold-import"])
    create_app_probe = _invoke_worker(["--worker-mode", "create-app"])
    local_json = _invoke_worker(["--worker-mode", "local_json", *common])
    sqlite_wal = _invoke_worker(["--worker-mode", "sqlite_wal", *common])

    report: dict[str, tp.Any] = {
        "schema": "eyvan.control-plane-memory-benchmark.v1",
        "observed_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "parameters": {
            "workloads": args.workloads,
            "active_workloads": args.active_workloads,
            "cells": args.cells,
            "ticks": args.ticks,
            "proxy_requests": args.proxy_requests,
        },
        "cold_import": cold_import,
        "create_app": create_app_probe,
        "local_json": local_json,
        "sqlite_wal": sqlite_wal,
        "comparison": {
            "steady_rss_delta_mib": round(local_json["steady_rss_mib"] - sqlite_wal["steady_rss_mib"], 2),
            "max_rss_delta_mib": round(local_json["max_rss_mib"] - sqlite_wal["max_rss_mib"], 2),
            "tracemalloc_peak_delta_mib": round(
                local_json["tracemalloc_peak_mib"] - sqlite_wal["tracemalloc_peak_mib"], 2
            ),
            "commit_p50_speedup_x": _safe_ratio(
                local_json["single_write_commit"]["p50_ms"],
                sqlite_wal["single_write_commit"]["p50_ms"],
            ),
            "commit_p99_speedup_x": _safe_ratio(
                local_json["single_write_commit"]["p99_ms"],
                sqlite_wal["single_write_commit"]["p99_ms"],
            ),
            "tick_p50_speedup_x": _safe_ratio(
                local_json["controller_tick"]["p50_ms"],
                sqlite_wal["controller_tick"]["p50_ms"],
            ),
            "tick_p99_speedup_x": _safe_ratio(
                local_json["controller_tick"]["p99_ms"],
                sqlite_wal["controller_tick"]["p99_ms"],
            ),
        },
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
