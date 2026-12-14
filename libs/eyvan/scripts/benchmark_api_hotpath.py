# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible API startup, RSS, and hot-route benchmark for Eyvan.

Measures:
- Cold ``import eyvan.server.api.app`` time (ms) and RSS (MiB) in isolated subprocesses.
- Cold ``create_app()`` startup time (ms) and post-create RSS (MiB) in isolated subprocesses.
- Cold ``import eyvan.assistant_knowledge`` time (ms) and RSS (MiB).
- Hot ASGI route RPS and p50/p95/p99 latency over a populated control plane:
  - ``GET /healthz``
  - ``GET /api/v1/workloads`` (100 workloads)
  - ``GET /api/v1/workloads/{id}``
  - ``GET /api/v1/fleets``
  - ``GET /api/v1/cells`` (20 cells)
  - ``GET /api/v1/tracking/runs`` (100 runs with overlays + NaN/Inf sanitization)
  - ``POST /inference/{deployment_id}/v1/chat/completions`` (prefix routing + mock upstream)
  - Auth middleware / dependency hotpaths (bootstrap bearer, dashboard session cookie, dev headers)
- Microbenchmarks for ``tracking_proxy.sanitize_json_value`` and ``assistant_knowledge`` lookups.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import typing as tp
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median


def _current_rss_mib() -> float:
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
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024.0


def _percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[idx]


def _summarize(samples_ms: list[float], total_s: float) -> dict[str, tp.Any]:
    count = len(samples_ms)
    return {
        "count": count,
        "rps": round(count / total_s, 1) if total_s > 0 else 0.0,
        "p50_ms": round(_percentile(samples_ms, 0.50), 3),
        "p95_ms": round(_percentile(samples_ms, 0.95), 3),
        "p99_ms": round(_percentile(samples_ms, 0.99), 3),
        "mean_ms": round(mean(samples_ms), 3) if samples_ms else 0.0,
    }


def _probe_subprocess(code: str, *, runs: int = 3) -> dict[str, tp.Any]:
    eyvan_root = str(Path(__file__).resolve().parents[1])
    results: list[dict[str, tp.Any]] = []
    with tempfile.TemporaryDirectory(prefix="eyvan-api-bench-probe-") as tmpdir:
        env = dict(os.environ)
        env["HOME"] = tmpdir
        env["ENABLE_DISTRIBUTED_INIT"] = "0"
        env["JAX_PLATFORMS"] = "cpu"
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{eyvan_root}:{existing_py}" if existing_py else eyvan_root
        for _ in range(runs):
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=eyvan_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Probe failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
            results.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    summary: dict[str, tp.Any] = {"runs": runs}
    for key in results[0]:
        vals = [r[key] for r in results]
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            summary[key] = round(float(median(vals)), 3)
        else:
            summary[key] = vals[-1]
    return summary


_RSS_SNIPPET = """
def rss():
    p = Path('/proc/self/statm')
    if p.exists():
        return (int(p.read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')) / (1024 * 1024)
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024 * 1024) if sys.platform == 'darwin' else raw / 1024.0
"""

_COLD_IMPORT_APP_CODE = (
    "import json, os, resource, subprocess, sys, time\nfrom pathlib import Path\n"
    + _RSS_SNIPPET
    + """
t0 = time.perf_counter()
import eyvan.server.api.app  # noqa: F401
elapsed_ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({
    'import_ms': round(elapsed_ms, 3),
    'rss_mib': round(rss(), 2),
    'sys_modules': len(sys.modules),
    'loaded_pygments': 'pygments' in sys.modules,
    'loaded_assistant': 'eyvan.server.api.assistant' in sys.modules,
    'loaded_mcp': 'eyvan.server.api.mcp_routes' in sys.modules,
    'loaded_knowledge': 'eyvan.assistant_knowledge' in sys.modules,
}))
"""
)

_CREATE_APP_CODE = (
    "import json, os, resource, subprocess, sys, tempfile, time\nfrom pathlib import Path\n"
    + _RSS_SNIPPET
    + """
with tempfile.TemporaryDirectory(prefix='eyvan-create-app-') as tmp:
    t0 = time.perf_counter()
    from eyvan.config import EyvanSettings
    from eyvan.server.api.app import create_app
    from eyvan.server.persistence.memory import InMemoryRepository
    t1 = time.perf_counter()
    app = create_app(
        settings=EyvanSettings(controller_enabled=False, artifact_store_uri=str(Path(tmp) / 'artifacts')),
        repository=InMemoryRepository(),
    )
    t2 = time.perf_counter()
    print(json.dumps({
        'import_ms': round((t1 - t0) * 1000.0, 3),
        'create_app_ms': round((t2 - t1) * 1000.0, 3),
        'total_ms': round((t2 - t0) * 1000.0, 3),
        'rss_mib': round(rss(), 2),
        'route_count': len(app.routes),
        'sys_modules': len(sys.modules),
        'loaded_pygments': 'pygments' in sys.modules,
        'loaded_knowledge': 'eyvan.assistant_knowledge' in sys.modules,
    }))
"""
)

_COLD_IMPORT_KNOWLEDGE_CODE = (
    "import json, os, resource, subprocess, sys, time\nfrom pathlib import Path\n"
    + _RSS_SNIPPET
    + """
t0 = time.perf_counter()
import eyvan.assistant_knowledge as ak
elapsed_ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({
    'import_ms': round(elapsed_ms, 3),
    'rss_mib': round(rss(), 2),
    'catalog_loaded_at_import': ak.is_catalog_loaded(),
}))
"""
)


def _build_synthetic_tracking_runs(count: int = 100, *, include_non_finite: bool = False) -> list[dict[str, tp.Any]]:
    runs: list[dict[str, tp.Any]] = []
    for idx in range(count):
        runs.append(
            {
                "run_id": f"run-{idx:04d}",
                "workload_id": f"wl-{idx:04d}",
                "name": f"bench-run-{idx:04d}",
                "group": f"grp-{idx % 4}",
                "owner": "alice" if idx % 2 == 0 else "bob",
                "visibility": "team",
                "shared_with": [],
                "tags": ["bench", f"tier-{idx % 3}"],
                "status": "running" if idx % 3 == 0 else "finished",
                "summary": {
                    "loss": 1.25 - (idx * 0.005),
                    "grad_norm": float("nan") if (include_non_finite and idx % 10 == 0) else 0.42,
                    "throughput": float("inf") if (include_non_finite and idx % 17 == 0) else 1280.5,
                    "eval": {
                        "acc": 0.85,
                        "ppl": 4.2,
                        "samples": [0.1, 0.2, float("-inf") if (include_non_finite and idx % 25 == 0) else 0.3],
                    },
                },
                "config": {"lr": 1e-4, "batch_size": 32, "layers": [16, 32, 64]},
            }
        )
    return runs


async def _run_hot_routes(iterations: int, warmup: int) -> dict[str, tp.Any]:
    import httpx

    from eyvan import assistant_knowledge as ak
    from eyvan.config import EyvanSettings
    from eyvan.records import (
        CapacityClass,
        CapacityPoolRecord,
        CellRecord,
        CellState,
        CommandExecution,
        InferenceReplicaState,
        InferenceReplicaTelemetry,
        OrganizationRecord,
        Principal,
        ProjectRecord,
        ResourceVector,
        Role,
        RoleGrant,
        WorkloadDefinition,
        WorkloadRecord,
        WorkloadState,
    )
    from eyvan.server.api.app import create_app
    from eyvan.server.api.dashboard_sessions import SESSION_COOKIE
    from eyvan.server.api.tracking_proxy import enrich_runs_snapshot, sanitize_json_value
    from eyvan.server.persistence.memory import InMemoryRepository

    with tempfile.TemporaryDirectory(prefix="eyvan-api-hotpath-") as tmpdir:
        tmp = Path(tmpdir)
        repo = InMemoryRepository()
        bootstrap_token = "eyvan-bench-bootstrap-synthetic-token-0001"
        admin_principal = Principal(
            subject="alice",
            display_name="Alice Bench",
            grants=(
                RoleGrant(role=Role.FLEET_ADMIN),
                RoleGrant(role=Role.PROJECT_ADMIN, org_id="acme", project_id="research"),
            ),
        )

        class _FastVerifier:
            async def verify(self, token: str) -> Principal:
                if token == "bench-oidc-token":
                    return admin_principal
                raise ValueError("invalid token")

        settings = EyvanSettings(
            controller_enabled=False,
            dev_auth_enabled=True,
            bootstrap_token=bootstrap_token,
            artifact_token_key="bench-artifact-token-synthetic-key-0001",
            artifact_store_uri=str(tmp / "artifacts"),
            tracker_url="http://192.0.2.10:8787",
            tracker_token="tracker-synthetic-token",
            public_url="http://127.0.0.1:8080",
        )
        app = create_app(settings=settings, repository=repo, verifier=_FastVerifier())
        service = app.state.service

        # Populate realistic fleet/cell/workload/inference state directly via repo/service.
        now = datetime.now(UTC)
        vec = ResourceVector(cpu=8, memory_gib=64, tpu=4)
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="acme", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="acme", id="research", owner="alice", created_by="alice"))
            for i in range(4):
                await tx.put_capacity_pool(
                    CapacityPoolRecord(
                        id=f"pool-{i}",
                        fleet_name=f"fleet-{i}",
                        node_type="v5p-8",
                        provider="local",
                        region="us-central1",
                        zone="us-central1-a",
                        capacity=vec,
                        allocatable=vec,
                        accelerator_type="v5p-8",
                        capacity_class=CapacityClass.ON_DEMAND,
                        agent_endpoint=f"http://192.0.2.{20 + i}:8081",
                    )
                )
            for i in range(20):
                await tx.put_cell(
                    CellRecord(
                        id=f"cell-{i:02d}",
                        pool_id=f"pool-{i % 4}",
                        provider="local",
                        region="us-central1",
                        zone="us-central1-a",
                        capacity_class=CapacityClass.ON_DEMAND,
                        capacity=vec,
                        allocatable=vec,
                        state=CellState.READY,
                        labels={"fleet": f"fleet-{i % 4}", "accelerator_type": "v5p-8"},
                    )
                )
            for i in range(100):
                await tx.put_workload(
                    WorkloadRecord(
                        id=f"wl-{i:04d}",
                        org_id="acme",
                        project_id="research",
                        created_by="alice",
                        state=WorkloadState.RUNNING if i % 3 == 0 else WorkloadState.SUCCEEDED,
                        spec=WorkloadDefinition(
                            name=f"train-job-{i:04d}",
                            execution=CommandExecution(command=f"python train.py --step {i}"),
                            capacity_class=CapacityClass.ON_DEMAND,
                        ),
                    )
                )

        # Configure mock tracking upstream returning 100 runs.
        synthetic_runs = _build_synthetic_tracking_runs(100, include_non_finite=False)
        synthetic_runs_nan = _build_synthetic_tracking_runs(100, include_non_finite=True)
        tracking_payload_bytes = json.dumps({"runs": synthetic_runs}, allow_nan=False).encode("utf-8")

        def _tracking_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=tracking_payload_bytes,
                headers={"content-type": "application/json"},
            )

        app.state.tracking_transport = httpx.MockTransport(_tracking_handler)

        inf_upstream_resp = json.dumps(
            {
                "id": "chatcmpl-bench",
                "object": "chat.completion",
                "model": "qwen3-27b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        ).encode("utf-8")

        async def _inf_upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=inf_upstream_resp, headers={"content-type": "application/json"})

        app.state.inference_router._custom_transport = httpx.MockTransport(_inf_upstream)
        app.state.inference_router._allow_loopback_upstreams = True

        # Register a dashboard session for session cookie auth benchmark.
        session_cookie_val = app.state.dashboard_sessions.create_session(
            access_token="bench-oidc-token",
            id_token=None,
            expires_in=3600,
        )

        bearer_headers = {"Authorization": f"Bearer {bootstrap_token}"}
        dev_headers = {
            "X-Eyvan-User": "alice",
            "X-Eyvan-Org": "acme",
            "X-Eyvan-Project": "research",
            "X-Eyvan-Roles": "admin",
        }
        cookie_headers = {"Cookie": f"{SESSION_COOKIE}={session_cookie_val}"}

        results: dict[str, tp.Any] = {}
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                # Create an active inference deployment + READY replica through the real API.
                create_dep = await client.post(
                    "/api/v1/inference/deployments",
                    headers=bearer_headers,
                    json={
                        "org_id": "acme",
                        "project_id": "research",
                        "slug": "bench-llm",
                        "name": "Bench LLM",
                        "engine_spec": {
                            "engine": "esurge",
                            "model": "Qwen/Qwen3-27B",
                            "served_model_name": "qwen3-27b",
                            "port": 8001,
                        },
                        "capacity_policy": {
                            "shape": "v6e-8",
                            "zones": ["us-central1-a"],
                            "capacity_class": "on_demand",
                        },
                        "autoscale_policy": {"min_replicas": 1, "target_replicas": 1, "max_replicas": 2},
                    },
                )
                assert create_dep.status_code == 201, create_dep.text
                dep_payload = create_dep.json()
                dep_id = dep_payload["deployment"]["id"]
                inf_api_key = dep_payload["api_key"]
                rep = await service.spawn_inference_replica(dep_id)
                assert rep is not None
                async with repo.transaction() as tx:
                    await tx.put_inference_replica(
                        rep.model_copy(
                            update={
                                "state": InferenceReplicaState.READY,
                                "endpoint_url": "http://192.0.2.50:8001",
                                "cell_id": "cell-00",
                                "telemetry": InferenceReplicaTelemetry(
                                    kv_cache_utilization=0.25,
                                    observed_at=now,
                                ),
                            }
                        )
                    )
                inf_headers = {"Authorization": f"Bearer {inf_api_key}", "Content-Type": "application/json"}
                inf_body = json.dumps(
                    {"model": "qwen3-27b", "messages": [{"role": "user", "content": "Hello benchmark!"}]}
                ).encode("utf-8")

                async def _bench(
                    name: str,
                    method: str,
                    url: str,
                    *,
                    headers: dict[str, str] | None = None,
                    content: bytes | None = None,
                    iters: int = iterations,
                ) -> None:
                    for _ in range(warmup):
                        resp = await client.request(method, url, headers=headers, content=content)
                        assert resp.status_code == 200, f"{name} warmup failed: {resp.status_code} {resp.text[:200]}"
                    samples: list[float] = []
                    t_start = time.perf_counter()
                    for _ in range(iters):
                        t0 = time.perf_counter()
                        resp = await client.request(method, url, headers=headers, content=content)
                        samples.append((time.perf_counter() - t0) * 1000.0)
                        assert resp.status_code == 200, f"{name} failed: {resp.status_code}"
                    total_s = time.perf_counter() - t_start
                    results[name] = _summarize(samples, total_s)

                await _bench("healthz", "GET", "/healthz")
                await _bench(
                    "workloads_list_100",
                    "GET",
                    "/api/v1/workloads?org_id=acme&project_id=research",
                    headers=bearer_headers,
                    iters=max(40, iterations // 2),
                )
                await _bench("workload_get", "GET", "/api/v1/workloads/wl-0000", headers=bearer_headers)
                await _bench(
                    "fleets_list", "GET", "/api/v1/fleets?org_id=acme&project_id=research", headers=bearer_headers
                )
                await _bench("cells_list_20", "GET", "/api/v1/cells", headers=bearer_headers)
                await _bench(
                    "tracking_runs_100",
                    "GET",
                    "/api/v1/tracking/runs?org_id=acme&project_id=research",
                    headers=bearer_headers,
                    iters=max(40, iterations // 2),
                )
                await _bench(
                    "inference_proxy_chat",
                    "POST",
                    f"/inference/{dep_id}/v1/chat/completions",
                    headers=inf_headers,
                    content=inf_body,
                )
                await _bench("auth_bootstrap_bearer", "GET", "/api/v1/session", headers=bearer_headers)
                await _bench("auth_dashboard_cookie", "GET", "/api/v1/session", headers=cookie_headers)
                await _bench("auth_dev_headers", "GET", "/api/v1/session", headers=dev_headers)

            # Direct microbenchmarks for tracking sanitization, run enrichment, and knowledge lookup.
            san_iters = max(100, iterations)
            for _ in range(10):
                sanitize_json_value(synthetic_runs_nan)
            san_samples: list[float] = []
            t_start = time.perf_counter()
            for _ in range(san_iters):
                t0 = time.perf_counter()
                sanitize_json_value(synthetic_runs_nan)
                san_samples.append((time.perf_counter() - t0) * 1000.0)
            results["micro_sanitize_json_100runs"] = _summarize(san_samples, time.perf_counter() - t_start)

            enr_iters = max(60, iterations // 2)
            for _ in range(5):
                await enrich_runs_snapshot(
                    synthetic_runs,
                    service=service,
                    store=app.state.collaboration_store,
                    principal=admin_principal,
                    org_id="acme",
                    project_id="research",
                )
            enr_samples: list[float] = []
            t_start = time.perf_counter()
            for _ in range(enr_iters):
                t0 = time.perf_counter()
                await enrich_runs_snapshot(
                    synthetic_runs,
                    service=service,
                    store=app.state.collaboration_store,
                    principal=admin_principal,
                    org_id="acme",
                    project_id="research",
                )
                enr_samples.append((time.perf_counter() - t0) * 1000.0)
            results["micro_enrich_runs_100"] = _summarize(enr_samples, time.perf_counter() - t_start)

            ak.list_trainers()
            ak_samples: list[float] = []
            t_start = time.perf_counter()
            for _ in range(san_iters):
                t0 = time.perf_counter()
                ak.list_trainers()
                ak.describe_trainer("sft")
                ak.validate_trainer_arguments("sft", {"learning_rate": 1e-4, "num_train_epochs": 2})
                ak_samples.append((time.perf_counter() - t0) * 1000.0)
            results["micro_knowledge_lookup"] = _summarize(ak_samples, time.perf_counter() - t_start)

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Eyvan API startup, RSS, and hot routes.")
    parser.add_argument("--iterations", type=int, default=200, help="Measured iterations per hot route.")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations per hot route.")
    parser.add_argument("--probe-runs", type=int, default=3, help="Isolated subprocess runs for cold import/startup.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON results.")
    args = parser.parse_args(argv)

    cold_import_app = _probe_subprocess(_COLD_IMPORT_APP_CODE, runs=args.probe_runs)
    create_app_probe = _probe_subprocess(_CREATE_APP_CODE, runs=args.probe_runs)
    cold_import_knowledge = _probe_subprocess(_COLD_IMPORT_KNOWLEDGE_CODE, runs=args.probe_runs)
    routes = asyncio.run(_run_hot_routes(args.iterations, args.warmup))

    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cold_import_app": cold_import_app,
        "create_app": create_app_probe,
        "cold_import_knowledge": cold_import_knowledge,
        "routes": routes,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Eyvan API Hotpath Benchmark ===")
    print(
        f"cold_import_app:       {cold_import_app['import_ms']:7.1f} ms | "
        f"RSS {cold_import_app['rss_mib']:6.1f} MiB | modules={cold_import_app['sys_modules']} | "
        f"pygments={cold_import_app['loaded_pygments']} assistant={cold_import_app['loaded_assistant']} "
        f"mcp={cold_import_app['loaded_mcp']} knowledge={cold_import_app['loaded_knowledge']}"
    )
    print(
        f"create_app:            {create_app_probe['total_ms']:7.1f} ms "
        f"(import {create_app_probe['import_ms']:.1f} + create {create_app_probe['create_app_ms']:.1f}) | "
        f"RSS {create_app_probe['rss_mib']:6.1f} MiB | routes={create_app_probe['route_count']} | "
        f"modules={create_app_probe['sys_modules']} pygments={create_app_probe['loaded_pygments']} "
        f"knowledge={create_app_probe['loaded_knowledge']}"
    )
    print(
        f"cold_import_knowledge: {cold_import_knowledge['import_ms']:7.1f} ms | "
        f"RSS {cold_import_knowledge['rss_mib']:6.1f} MiB | "
        f"catalog_loaded={cold_import_knowledge['catalog_loaded_at_import']}"
    )
    print("\n--- Hot Routes & Microbenchmarks ---")
    for name, stats in routes.items():
        print(
            f"  {name:28s}  {stats['rps']:8.1f} req/s | "
            f"p50={stats['p50_ms']:6.3f} ms  p95={stats['p95_ms']:6.3f} ms  p99={stats['p99_ms']:6.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
