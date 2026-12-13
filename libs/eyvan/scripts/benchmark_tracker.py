# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Benchmark Python tracker vs Rust eyvan-tracker (segment ingest, query p50/p99, RSS).

Generates a synthetic multi-run tracking corpus (default: 50 runs / 10M scalars
matching Phase 0 & Phase 3 of the Eyvan Performance & Rust Roadmap) and measures:
- Segment ingest wall time, segments/sec, and scalars/sec
- HTTP query p50/p99 latency across `list_runs`, `run_detail`, `series`, `histograms`,
  `episodes`, `tables`, and `media`
- Steady-state server RSS (MiB)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from eyvan.server.local.tracker import discover_tracker_binary
from eyvan.track._format import SegmentName, blob_key, encode_segment
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker.index import TrackingIndex

_BASE = "/api/v1/tracking"
_TOKEN = "synthetic-bench-token"
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rss_mib(pid: int) -> float | None:
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
    if out.returncode == 0 and out.stdout.strip().isdigit():
        return round(int(out.stdout.strip()) / 1024.0, 2)
    return None


def _percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _generate_run_worker(args: tuple[str, int, int, int, int]) -> tuple[int, int]:
    store_root, run_idx, segments_per_run, steps_per_segment, metrics_per_step = args
    store = LocalTrackingStore(store_root)
    run_id = f"run-{run_idx:03d}"
    base_t = 1_700_000_000.0 + run_idx * 1000.0
    metric_names = [f"train/metric_{m:02d}" for m in range(metrics_per_step)]
    if metric_names:
        metric_names[0] = "train/loss"

    seg_count = 0
    scalar_count = 0

    meta_seg = SegmentName(1, 0, "bbbbbbbbbbbb", 0).filename
    store.put(
        f"org/project/{run_id}/meta/{meta_seg}",
        encode_segment(
            [
                {
                    "op": "start",
                    "t": base_t,
                    "name": f"Benchmark Run {run_idx}",
                    "group": f"grp-{run_idx % 5}",
                    "tags": ["bench", "rl"],
                    "owner": "bench-user",
                    "visibility": "team",
                },
                {"op": "config", "t": base_t + 1.0, "config": {"lr": 1e-4, "run_idx": run_idx}},
                {"op": "finish", "t": base_t + 500.0, "status": "finished"},
            ]
        ),
    )
    seg_count += 1

    step = 0
    for seq in range(segments_per_run):
        records = []
        for _ in range(steps_per_segment):
            vals = {name: round(1.0 / (step + m + 1), 6) for m, name in enumerate(metric_names)}
            records.append({"step": step, "t": base_t + step * 0.1, "v": vals, "x": {"frames": step * 16}})
            step += 1
            scalar_count += metrics_per_step
        name = SegmentName(1, 0, "bbbbbbbbbbbb", seq).filename
        store.put(f"org/project/{run_id}/scalars/{name}", encode_segment(records))
        seg_count += 1

    # Add representative hist / episodes / tables / media on the first 5 runs for query benchmarking.
    if run_idx < 5:
        name = SegmentName(1, 0, "bbbbbbbbbbbb", 0).filename
        store.put(
            f"org/project/{run_id}/hist/{name}",
            encode_segment(
                [
                    {
                        "key": "advantages",
                        "step": s * 10,
                        "t": base_t + s,
                        "edges": [0.0, 1.0, 2.0, 3.0],
                        "counts": [2, 4, 2],
                        "n": 8,
                        "under": 0,
                        "over": 0,
                        "nonfinite": 0,
                        "min": 0.0,
                        "max": 3.0,
                        "mean": 1.5,
                        "std": 0.7,
                        "x": {},
                    }
                    for s in range(20)
                ]
            ),
        )
        store.put(
            f"org/project/{run_id}/episodes/{name}",
            encode_segment(
                [
                    {
                        "t": base_t + e,
                        "step": e * 5,
                        "ret": float(e % 20),
                        "length": 100 + e,
                        "success": bool(e % 2),
                        "kind": "train" if e % 5 else "eval",
                        "actor": f"actor {e % 4}",
                        "env": f"env-{e % 2}",
                        "seed": e,
                        "policy_version": e,
                        "learner_version": e + (e % 3),
                        "checkpoint": None,
                        "x": {},
                        "extra": {},
                    }
                    for e in range(40)
                ]
            ),
        )
        blob_bytes = b"synthetic-image-bytes"
        digest = hashlib.sha256(blob_bytes).hexdigest()
        ref = {"sha256": digest, "content_type": "image/png", "bytes": len(blob_bytes)}
        store.put(f"org/project/{blob_key(run_id, digest)}", blob_bytes)
        store.put(
            f"org/project/{run_id}/tables/{name}",
            encode_segment(
                [
                    {
                        "t": base_t + 10.0,
                        "step": 10,
                        "key": "eval/cases",
                        "columns": ["case", "score", "img"],
                        "rows": [[f"c{r}", r * 0.5, ref] for r in range(20)],
                    }
                ]
            ),
        )
        store.put(
            f"org/project/{run_id}/media/{name}",
            encode_segment(
                [{"t": base_t + m, "step": m, "key": "frames", "caption": f"f{m}", "blob": ref} for m in range(10)]
            ),
        )
        seg_count += 4

    return seg_count, scalar_count


def _build_corpus(
    store_dir: Path,
    *,
    runs: int,
    segments_per_run: int,
    steps_per_segment: int,
    metrics_per_step: int,
) -> tuple[int, int]:
    store_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(str(store_dir), i, segments_per_run, steps_per_segment, metrics_per_step) for i in range(runs)]
    total_segs = 0
    total_scalars = 0
    workers = min(os.cpu_count() or 4, runs, 8)
    if workers <= 1:
        for task in tasks:
            s, sc = _generate_run_worker(task)
            total_segs += s
            total_scalars += sc
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for s, sc in pool.map(_generate_run_worker, tasks):
                total_segs += s
                total_scalars += sc
    return total_segs, total_scalars


def _wait_healthy(url: str, proc: subprocess.Popen[str], timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=5.0, trust_env=False, follow_redirects=False) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5.0)
                raise RuntimeError(f"server exited early ({proc.returncode}): {out}\n{err}")
            try:
                resp = client.get(f"{url}{_BASE}/health")
                if resp.status_code == 200 and resp.json().get("status") == "ok":
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.05)
    raise RuntimeError(f"tracker at {url} did not become healthy within {timeout_s}s")


def _benchmark_queries(url: str, iterations: int) -> dict[str, dict[str, float]]:
    endpoints: list[tuple[str, str, dict[str, Any]]] = [
        ("list_runs", "/runs", {"org_id": "org", "project_id": "project"}),
        ("run_detail", "/runs/run-000", {"org_id": "org", "project_id": "project"}),
        (
            "series",
            "/runs/run-000/series",
            {"org_id": "org", "project_id": "project", "key": "train/loss", "points": 1000},
        ),
        ("histograms", "/runs/run-000/histograms", {"org_id": "org", "project_id": "project", "key": "advantages"}),
        ("episodes", "/runs/run-000/episodes", {"org_id": "org", "project_id": "project"}),
        ("tables", "/runs/run-000/tables", {"org_id": "org", "project_id": "project", "key": "eval/cases"}),
        ("media", "/runs/run-000/media", {"org_id": "org", "project_id": "project"}),
    ]
    results: dict[str, dict[str, float]] = {}
    with httpx.Client(timeout=30.0, trust_env=False, follow_redirects=False) as client:
        # Warmup once per endpoint
        for _label, path, params in endpoints:
            resp = client.get(f"{url}{_BASE}{path}", params=params, headers=_AUTH)
            resp.raise_for_status()
        for label, path, params in endpoints:
            latencies_ms: list[float] = []
            for _ in range(iterations):
                t0 = time.perf_counter()
                resp = client.get(f"{url}{_BASE}{path}", params=params, headers=_AUTH)
                resp.raise_for_status()
                _ = resp.content
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            results[label] = {
                "p50_ms": round(_percentile(latencies_ms, 0.50), 3),
                "p99_ms": round(_percentile(latencies_ms, 0.99), 3),
            }
    return results


def _benchmark_server(
    label: str,
    argv: list[str],
    store_uri: str,
    db_path: Path,
    *,
    total_segments: int,
    total_scalars: int,
    query_iterations: int,
    ingest_direct: bool,
    rust_binary: Path | None = None,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["EYVAN_TRACKER_TOKEN"] = _TOKEN
    eyvan_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{eyvan_root}:{existing_pp}" if existing_pp else eyvan_root

    # 1. Measure cold ingest directly into fresh DB
    t0 = time.perf_counter()
    if ingest_direct:
        idx = TrackingIndex(db_path)
        try:
            res = idx.scan(
                LocalTrackingStore(store_uri.removeprefix("file://"))
                if store_uri.startswith("file://")
                else LocalTrackingStore(store_uri)
            )
            assert res.errors == 0
        finally:
            idx.close()
    else:
        assert rust_binary is not None
        scan_proc = subprocess.run(
            [str(rust_binary), "--store", store_uri, "--db", str(db_path), "--scan-once"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        scan_json = json.loads(scan_proc.stdout)
        assert scan_json["errors"] == 0
    ingest_s = time.perf_counter() - t0

    # 2. Boot live HTTP server on pre-indexed DB and measure query latency + steady-state RSS
    port = _free_port()
    full_argv = [
        *argv,
        "--store",
        store_uri,
        "--db",
        str(db_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--scan-interval",
        "3600",
    ]
    proc = subprocess.Popen(
        full_argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        _wait_healthy(url, proc)
        queries = _benchmark_queries(url, query_iterations)
        rss_mb = _rss_mib(proc.pid)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    return {
        "backend": label,
        "ingest_s": round(ingest_s, 4),
        "segments_per_sec": round(total_segments / max(ingest_s, 1e-9), 2),
        "scalars_per_sec": round(total_scalars / max(ingest_s, 1e-9), 2),
        "rss_mib": rss_mb,
        "queries": queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Python tracker vs Rust eyvan-tracker")
    parser.add_argument("--runs", type=int, default=50, help="Number of synthetic runs (default: 50)")
    parser.add_argument("--segments-per-run", type=int, default=20, help="Scalar segments per run (default: 20)")
    parser.add_argument("--steps-per-segment", type=int, default=500, help="Steps per scalar segment (default: 500)")
    parser.add_argument("--metrics-per-step", type=int, default=20, help="Scalar metrics per step (default: 20)")
    parser.add_argument("--queries", type=int, default=50, help="Iterations per query endpoint (default: 50)")
    parser.add_argument("--rust-binary", type=Path, default=None, help="Explicit path to eyvan-tracker binary")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON receipt")
    args = parser.parse_args()

    rust_binary = args.rust_binary or discover_tracker_binary()
    if rust_binary is None:
        raise SystemExit(
            "eyvan-tracker Rust binary not found; pass --rust-binary or build with "
            "`cargo build --release --manifest-path libs/eyvan/rust/Cargo.toml --bin eyvan-tracker`"
        )

    tmp_root = Path(tempfile.mkdtemp(prefix="eyvan-tracker-bench-"))
    try:
        store_dir = tmp_root / "store"
        t_gen = time.perf_counter()
        total_segments, total_scalars = _build_corpus(
            store_dir,
            runs=args.runs,
            segments_per_run=args.segments_per_run,
            steps_per_segment=args.steps_per_segment,
            metrics_per_step=args.metrics_per_step,
        )
        gen_s = time.perf_counter() - t_gen
        store_uri = LocalTrackingStore(store_dir).root

        py_stats = _benchmark_server(
            "python",
            [sys.executable, "-m", "eyvan.track.tracker"],
            store_uri,
            tmp_root / "py.sqlite3",
            total_segments=total_segments,
            total_scalars=total_scalars,
            query_iterations=args.queries,
            ingest_direct=True,
        )
        rs_stats = _benchmark_server(
            "rust",
            [str(rust_binary)],
            store_uri,
            tmp_root / "rs.sqlite3",
            total_segments=total_segments,
            total_scalars=total_scalars,
            query_iterations=args.queries,
            ingest_direct=False,
            rust_binary=rust_binary,
        )

        receipt = {
            "corpus": {
                "runs": args.runs,
                "segments": total_segments,
                "scalars": total_scalars,
                "generation_s": round(gen_s, 3),
            },
            "python": py_stats,
            "rust": rs_stats,
            "speedup": {
                "ingest_x": round(py_stats["ingest_s"] / max(rs_stats["ingest_s"], 1e-9), 2),
                "list_runs_p99_x": round(
                    py_stats["queries"]["list_runs"]["p99_ms"] / max(rs_stats["queries"]["list_runs"]["p99_ms"], 1e-9),
                    2,
                ),
                "series_p99_x": round(
                    py_stats["queries"]["series"]["p99_ms"] / max(rs_stats["queries"]["series"]["p99_ms"], 1e-9),
                    2,
                ),
            },
        }
        print(json.dumps(receipt, indent=2))
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
