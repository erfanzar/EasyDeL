# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reproducible benchmark for Eyvan's worker log processing and experiment tracking stack.

Measures three workloads:
1. ``eyvan.track`` client scalar & media logging throughput (100k scalars via ``Run.log``
   and ``EyvanTracker.log_metrics``, plus media blob logging & dedup).
2. Python ``TrackingIndex.scan`` SQLite ingest throughput and query p50/p99 latency across
   ``list_runs``, ``run_detail``, ``series``, ``histograms``, ``episodes``, ``tables``, ``media``.
3. ``eyvan.worker.runtime.log_records`` multi-rank ``merge_pages`` (10k lines across 16 ranks),
   v2 draft/bound cursor encode/decode latency, and ``parse_journal_json`` / ``log_page_from_json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# Ensure this worktree's ``eyvan`` package is imported ahead of any site-packages editable install.
_PKG_ROOT = str(Path(__file__).resolve().parents[1])
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import eyvan.track as track  # noqa: E402
from eyvan.track._format import SegmentName, blob_key, encode_segment  # noqa: E402
from eyvan.track._store import LocalTrackingStore  # noqa: E402
from eyvan.track.tracker.index import TrackingIndex  # noqa: E402
from eyvan.worker.runtime.log_records import (  # noqa: E402
    CursorContext,
    CursorPosition,
    LogPage,
    LogRecord,
    decode_log_cursor,
    encode_log_cursor,
    log_page_from_json,
    merge_pages,
    parse_journal_json,
)


def _percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _stats_ms(samples_s: list[float]) -> dict[str, float]:
    ms = [s * 1000.0 for s in samples_s]
    return {
        "p50_ms": round(_percentile(ms, 0.50), 4),
        "p99_ms": round(_percentile(ms, 0.99), 4),
        "mean_ms": round(sum(ms) / max(len(ms), 1), 4),
    }


def bench_track_client(tmp_root: Path, *, total_scalars: int = 100_000, metrics_per_step: int = 10) -> dict[str, Any]:
    steps = total_scalars // metrics_per_step
    metric_names = [f"train/metric_{i:02d}" for i in range(metrics_per_step)]
    metric_names[0] = "train/loss"
    step_payloads = [
        {name: round(1.0 / (step + idx + 1), 6) for idx, name in enumerate(metric_names)} for step in range(steps)
    ]
    limits = track.TrackLimits(
        max_keys=2000,
        max_records_per_s=10_000_000,
        max_queued=max(steps * 2, 50_000),
        batch_records=1000,
    )

    # 1a. Run.log (low-level client)
    run_store = tmp_root / "client_run_store"
    spill_dir = tmp_root / "client_spill"
    t0 = time.perf_counter()
    run = track.start(
        "bench-run",
        project="bench",
        uri=str(run_store),
        spill_dir=spill_dir,
        limits=limits,
        flush_interval_s=30.0,
    )
    t_log_start = time.perf_counter()
    for step, values in enumerate(step_payloads):
        run.log(values, step=step, axes={"frames": step * 16})
    t_log_done = time.perf_counter()
    run.finish()
    t_end = time.perf_counter()

    run_bytes = sum(p.stat().st_size for p in run_store.rglob("*") if p.is_file())
    call_s = t_log_done - t_log_start
    e2e_s = t_end - t0

    # 1b. EyvanTracker.log_metrics (unified tracker)
    tracker_store = tmp_root / "client_tracker_store"
    t1 = time.perf_counter()
    tracker_run = track.start(
        "bench-tracker",
        project="bench",
        uri=str(tracker_store),
        spill_dir=spill_dir,
        limits=limits,
        flush_interval_s=30.0,
    )
    tracker = track.EyvanTracker(
        project="bench",
        name="bench-tracker",
        run=tracker_run,
        report_progress=False,
    )
    t_trk_start = time.perf_counter()
    for step, values in enumerate(step_payloads):
        tracker.log_metrics(values, step=step)
    t_trk_done = time.perf_counter()
    tracker_run.finish()
    t_trk_end = time.perf_counter()

    tracker_bytes = sum(p.stat().st_size for p in tracker_store.rglob("*") if p.is_file())
    trk_call_s = t_trk_done - t_trk_start
    trk_e2e_s = t_trk_end - t1

    # 1c. Media logging (500 calls across 20 unique 4 KiB PNG payloads)
    media_store = tmp_root / "client_media_store"
    blobs = [b"\x89PNG\r\n\x1a\n" + bytes([i % 251]) * 4088 for i in range(20)]
    t_m0 = time.perf_counter()
    mrun = track.start(
        "bench-media",
        project="bench",
        uri=str(media_store),
        spill_dir=spill_dir,
        limits=limits,
        flush_interval_s=30.0,
    )
    for i in range(500):
        mrun.media("eval/frames", blobs[i % len(blobs)], content_type="image/png", caption=f"frame-{i}", step=i)
    mrun.finish()
    media_s = time.perf_counter() - t_m0

    return {
        "total_scalars": steps * metrics_per_step,
        "steps": steps,
        "metrics_per_step": metrics_per_step,
        "run_log": {
            "call_s": round(call_s, 4),
            "call_scalars_per_sec": round((steps * metrics_per_step) / max(call_s, 1e-9), 1),
            "e2e_s": round(e2e_s, 4),
            "e2e_scalars_per_sec": round((steps * metrics_per_step) / max(e2e_s, 1e-9), 1),
            "store_bytes": run_bytes,
        },
        "eyvan_tracker_log_metrics": {
            "call_s": round(trk_call_s, 4),
            "call_scalars_per_sec": round((steps * metrics_per_step) / max(trk_call_s, 1e-9), 1),
            "e2e_s": round(trk_e2e_s, 4),
            "e2e_scalars_per_sec": round((steps * metrics_per_step) / max(trk_e2e_s, 1e-9), 1),
            "store_bytes": tracker_bytes,
        },
        "media_500": {
            "e2e_s": round(media_s, 4),
            "items_per_sec": round(500 / max(media_s, 1e-9), 1),
        },
    }


def bench_tracker_index(
    tmp_root: Path,
    *,
    runs: int = 10,
    segments_per_run: int = 10,
    steps_per_segment: int = 200,
    metrics_per_step: int = 10,
    query_iters: int = 40,
) -> dict[str, Any]:
    store_dir = tmp_root / "index_store"
    store = LocalTrackingStore(store_dir)
    metric_names = [f"train/metric_{m:02d}" for m in range(metrics_per_step)]
    metric_names[0] = "train/loss"

    total_segments = 0
    total_scalars = 0
    for run_idx in range(runs):
        run_id = f"run-{run_idx:03d}"
        base_t = 1_700_000_000.0 + run_idx * 1000.0
        meta_seg = SegmentName(1, 0, "aaaaaaaaaaaa", 0).filename
        store.put(
            f"org/project/{run_id}/meta/{meta_seg}",
            encode_segment(
                [
                    {
                        "op": "start",
                        "t": base_t,
                        "name": f"Bench Run {run_idx}",
                        "group": f"grp-{run_idx % 3}",
                        "tags": ["bench", "rl"],
                        "owner": "bench-user",
                        "visibility": "team",
                    },
                    {"op": "config", "t": base_t + 1.0, "config": {"lr": 1e-4, "run_idx": run_idx}},
                    {"op": "finish", "t": base_t + 500.0, "status": "finished"},
                ]
            ),
        )
        total_segments += 1
        step = 0
        for seq in range(segments_per_run):
            records = []
            for _ in range(steps_per_segment):
                vals = {name: round(1.0 / (step + m + 1), 6) for m, name in enumerate(metric_names)}
                records.append({"step": step, "t": base_t + step * 0.1, "v": vals, "x": {"frames": step * 16}})
                step += 1
                total_scalars += metrics_per_step
            seg = SegmentName(1, 0, "aaaaaaaaaaaa", seq).filename
            store.put(f"org/project/{run_id}/scalars/{seg}", encode_segment(records))
            total_segments += 1

        if run_idx < 3:
            seg0 = SegmentName(1, 0, "aaaaaaaaaaaa", 0).filename
            store.put(
                f"org/project/{run_id}/hist/{seg0}",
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
                f"org/project/{run_id}/episodes/{seg0}",
                encode_segment(
                    [
                        {
                            "t": base_t + e,
                            "step": e * 5,
                            "ret": float(e % 20),
                            "length": 100 + e,
                            "success": bool(e % 2),
                            "kind": "train" if e % 5 else "eval",
                            "actor": f"actor-{e % 4}",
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
            blob_bytes = b"synthetic-png-bytes"
            digest = hashlib.sha256(blob_bytes).hexdigest()
            ref = {"sha256": digest, "content_type": "image/png", "bytes": len(blob_bytes)}
            store.put(f"org/project/{blob_key(run_id, digest)}", blob_bytes)
            store.put(
                f"org/project/{run_id}/tables/{seg0}",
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
                f"org/project/{run_id}/media/{seg0}",
                encode_segment(
                    [{"t": base_t + m, "step": m, "key": "frames", "caption": f"f{m}", "blob": ref} for m in range(10)]
                ),
            )
            total_segments += 4

    db_path = tmp_root / "index.sqlite3"
    idx = TrackingIndex(db_path)
    try:
        t0 = time.perf_counter()
        res = idx.scan(store)
        scan_s = time.perf_counter() - t0
        assert res.errors == 0
        assert res.ingested_segments == total_segments

        query_fns: list[tuple[str, Any]] = [
            ("list_runs", lambda: idx.list_runs("org", "project")),
            ("run_detail", lambda: idx.run_detail("org", "project", "run-000")),
            ("series_step", lambda: idx.series("org", "project", "run-000", ["train/loss"], x="step", points=1000)),
            ("series_custom_x", lambda: idx.series("org", "project", "run-000", ["train/loss"], x="frames", points=500)),
            ("histograms", lambda: idx.histograms("org", "project", "run-000", "advantages")),
            ("episodes", lambda: idx.episodes("org", "project", "run-000")),
            ("tables", lambda: idx.tables("org", "project", "run-000", key="eval/cases")),
            ("media", lambda: idx.media("org", "project", "run-000")),
        ]
        queries: dict[str, dict[str, float]] = {}
        for label, fn in query_fns:
            fn()  # warmup
            samples: list[float] = []
            for _ in range(query_iters):
                qs = time.perf_counter()
                out = fn()
                assert out is not None
                samples.append(time.perf_counter() - qs)
            queries[label] = _stats_ms(samples)
    finally:
        idx.close()

    return {
        "segments": total_segments,
        "scalars": total_scalars,
        "scan_s": round(scan_s, 4),
        "segments_per_sec": round(total_segments / max(scan_s, 1e-9), 1),
        "scalars_per_sec": round(total_scalars / max(scan_s, 1e-9), 1),
        "queries": queries,
    }


def bench_log_records(
    *,
    ranks: int = 16,
    total_lines: int = 10_000,
    merge_iters: int = 50,
    cursor_iters: int = 1000,
    parse_iters: int = 25,
) -> dict[str, Any]:
    per_rank = total_lines // ranks
    base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    pages: dict[int, LogPage] = {}
    for rank in range(ranks):
        recs = tuple(
            LogRecord(
                message=f"rank={rank} step={i} loss={1.0 / (i + 1):.6f}",
                stream="stdout" if i % 5 else "stderr",
                timestamp=base + timedelta(microseconds=i * ranks * 100 + rank * 100),
                cursor=f"s=abc{rank:02d};i={i:06x};b=deadbeef;m={i:08x};t=61234567;x=abcdef01",
                rank=rank,
                pid=1000 + rank,
                host=f"192.0.2.{(rank % 200) + 1}",
            )
            for i in range(per_rank)
        )
        pages[rank] = LogPage(records=recs, next_cursor=recs[-1].cursor)

    # Warmup & benchmark merge_pages
    merged = merge_pages(pages)
    assert len(merged.records) == per_rank * ranks
    merge_samples: list[float] = []
    for _ in range(merge_iters):
        t0 = time.perf_counter()
        merged = merge_pages(pages)
        merge_samples.append(time.perf_counter() - t0)
    merge_stats = _stats_ms(merge_samples)
    merge_stats["records_per_sec"] = round(len(merged.records) / max(sum(merge_samples) / len(merge_samples), 1e-9), 1)

    # Cursor encode/decode (draft & bound v2 for 16 ranks)
    positions_map = {
        rank: f"s=abc{rank:02d};i=00ffff;b=deadbeef;m=00123456;t=61234567;x=abcdef01" for rank in range(ranks)
    }
    positions_seq = tuple(
        CursorPosition(rank=rank, cursor=cur, cell=f"cell-{rank // 4}", local=rank % 4)
        for rank, cur in positions_map.items()
    )
    ctx = CursorContext(
        attempt=3,
        workload="wl-bench-001",
        topology="topo-sha256-synthetic",
        ranks=tuple(range(ranks)),
    )

    draft_cursor = encode_log_cursor(positions_map, context=ctx, bound=False)
    bound_cursor = encode_log_cursor(positions_seq, context=ctx, bound=True)
    assert decode_log_cursor(draft_cursor, expected=ctx).kind == "workload-log" or hasattr(
        decode_log_cursor(draft_cursor, expected=ctx), "positions"
    )
    assert hasattr(decode_log_cursor(bound_cursor, expected=ctx), "positions")

    enc_draft_s: list[float] = []
    dec_draft_s: list[float] = []
    enc_bound_s: list[float] = []
    dec_bound_s: list[float] = []
    for _ in range(cursor_iters):
        t0 = time.perf_counter()
        c_d = encode_log_cursor(positions_map, context=ctx, bound=False)
        t1 = time.perf_counter()
        decode_log_cursor(c_d, expected=ctx)
        t2 = time.perf_counter()
        c_b = encode_log_cursor(positions_seq, context=ctx, bound=True)
        t3 = time.perf_counter()
        decode_log_cursor(c_b, expected=ctx)
        t4 = time.perf_counter()
        enc_draft_s.append(t1 - t0)
        dec_draft_s.append(t2 - t1)
        enc_bound_s.append(t3 - t2)
        dec_bound_s.append(t4 - t3)

    # parse_journal_json & log_page_from_json (2000 lines)
    journal_lines = "\n".join(
        json.dumps(
            {
                "MESSAGE": f"step={i} loss={1.0 / (i + 1):.6f} tok/s=42000",
                "PRIORITY": "6" if i % 4 else "3",
                "__REALTIME_TIMESTAMP": str(1_700_000_000_000_000 + i * 1000),
                "__CURSOR": f"s=abc;i={i:06x};b=deadbeef;m={i:08x};t=61234567;x=abcdef01",
                "_PID": "4242",
                "_HOSTNAME": "bench-node-0",
            }
        )
        for i in range(2000)
    )
    parse_journal_json(journal_lines, rank=0)
    journal_samples: list[float] = []
    for _ in range(parse_iters):
        t0 = time.perf_counter()
        page = parse_journal_json(journal_lines, rank=0)
        journal_samples.append(time.perf_counter() - t0)

    wire_payload = {
        "records": [rec.as_json() for rec in page.records],
        "next_cursor": page.next_cursor,
        "unavailable": False,
        "detail": "",
        "truncated_ranks": [],
    }
    log_page_from_json(wire_payload)
    wire_samples: list[float] = []
    for _ in range(parse_iters):
        t0 = time.perf_counter()
        out_page = log_page_from_json(wire_payload)
        wire_samples.append(time.perf_counter() - t0)
    assert len(out_page.records) == 2000

    return {
        "ranks": ranks,
        "total_lines": per_rank * ranks,
        "merge_pages": merge_stats,
        "cursor_encode_draft": _stats_ms(enc_draft_s),
        "cursor_decode_draft": _stats_ms(dec_draft_s),
        "cursor_encode_bound": _stats_ms(enc_bound_s),
        "cursor_decode_bound": _stats_ms(dec_bound_s),
        "parse_journal_json_2k": _stats_ms(journal_samples),
        "log_page_from_json_2k": _stats_ms(wire_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Eyvan worker log & tracking stack")
    parser.add_argument("--scalars", type=int, default=100_000, help="Total client scalars (default: 100000)")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output JSON receipt path")
    args = parser.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="eyvan-worker-track-bench-"))
    try:
        receipt = {
            "track_client": bench_track_client(tmp_root, total_scalars=args.scalars),
            "tracker_index": bench_tracker_index(tmp_root),
            "log_records": bench_log_records(),
        }
        print(json.dumps(receipt, indent=2))
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
