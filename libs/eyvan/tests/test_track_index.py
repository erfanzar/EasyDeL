# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Observable index contracts over real local immutable tracking segments."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from eyvan.track._format import SegmentName, encode_segment
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker.index import (
    _PROJECT_RECORD_STATS_SQL,
    _RECORD_STATS_TABLES,
    _RUN_RECORD_STATS_SQL,
    TrackingIndex,
)


def put(
    store: LocalTrackingStore,
    stream: str,
    records: list[dict[str, object]],
    *,
    run: str = "run",
    attempt: int = 1,
    rank: int = 0,
    seq: int = 0,
    writer: str = "bbbbbbbbbbbb",
) -> str:
    name = SegmentName(attempt, rank, writer, seq)
    key = f"org/project/{run}/{stream}/{name.filename}"
    store.put(key, encode_segment(records))
    return key


def scalar(step: int, value: object, *, t: float = 1000, axes: dict[str, float] | None = None) -> dict[str, object]:
    return {"step": step, "t": t, "v": {"loss": value}, "x": axes or {}}


def test_incremental_scan_rebuild_and_deleted_database_are_identical(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    db = tmp_path / "index.sqlite3"
    index = TrackingIndex(db)
    put(store, "meta", [{"op": "start", "t": 1000, "name": "training", "tags": ["ppo"], "group": "g"}])
    put(store, "meta", [{"op": "config", "t": 1001, "config": {"lr": 0.01}}], seq=1)
    put(store, "scalars", [scalar(0, 3.0), scalar(1, 2.0, axes={"frames": 50})])
    first = index.scan(store)
    assert first.ingested_segments == 3
    assert first.indexed_segments == 3
    assert first.errors == 0
    assert index.scan(store).ingested_segments == 0
    put(store, "meta", [{"op": "summary", "t": 1002, "summary": {"best": 2.0}}], seq=2)
    assert index.scan(store).ingested_segments == 1
    expected = (
        index.list_runs("org", "project"),
        index.run_detail("org", "project", "run"),
        index.series("org", "project", "run", ["loss"]),
    )
    db.unlink()
    assert index.rebuild(store).ingested_segments == 4
    assert (
        index.list_runs("org", "project"),
        index.run_detail("org", "project", "run"),
        index.series("org", "project", "run", ["loss"]),
    ) == expected
    fresh = TrackingIndex(tmp_path / "fresh.sqlite3")
    fresh.scan(store)
    assert fresh.run_detail("org", "project", "run") == expected[1]
    assert expected[1]["config"] == {"lr": 0.01}
    assert expected[1]["summary"] == {"best": 2.0}


def test_corrupt_segment_is_recorded_once_without_poisoning_good_segments(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    key = f"org/project/run/scalars/{SegmentName(1, 0, 'bbbbbbbbbbbb', 0).filename}"
    store.put(key, b"not gzip")
    put(store, "scalars", [scalar(1, 2)], seq=1)
    # The entire malformed segment is skipped, including its otherwise valid first row.
    put(store, "scalars", [scalar(2, 8), scalar(-1, 7)], seq=2)
    put(store, "histograms", [{"future": True}])
    store.put("org/project/run/meta/not-a-segment.json", b"{}")
    assert index.scan(store).errors == 2
    detail = index.run_detail("org", "project", "run")
    assert len(detail["errors"]) == 2
    assert detail["errors"][0]["segment"] == key
    assert index.series("org", "project", "run", ["loss"])["series"][0]["points"] == [[1, 2, 2, 2]]
    assert index.scan(store).ingested_segments == 0
    assert index.scan(store).errors == 0


def test_attempt_replay_rank_defaults_and_sequence_order(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "scalars", [scalar(0, 10), scalar(1, 11), scalar(2, 12)])
    put(store, "scalars", [scalar(1, 21), scalar(1, 22), scalar(3, 23)], attempt=2)
    put(store, "scalars", [scalar(1, 25)], attempt=2, seq=1)
    put(store, "scalars", [scalar(1, 90)], attempt=2, rank=3)
    index.scan(store)
    result = index.series("org", "project", "run", ["loss"], include_replayed=True)["series"][0]
    assert result["rank"] == 0
    assert result["points"] == [[0, 10, 10, 10], [1, 25, 25, 25], [2, 12, 12, 12], [3, 23, 23, 23]]
    assert result["attempts"] == [{"attempt": 1, "first_x": 0}, {"attempt": 2, "first_x": 1}]
    assert result["replayed"] == [{"attempt": 1, "points": [[1, 11]]}]
    assert index.series("org", "project", "run", ["loss"])["series"][0]["replayed"] == []
    assert index.series("org", "project", "run", ["loss"], rank=3)["series"][0]["points"] == [[1, 90, 90, 90]]


def test_metadata_order_and_per_writer_cumulative_stats(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(
        store,
        "meta",
        [
            {"op": "start", "t": 100, "name": "first", "workload_id": "wl-1"},
            {"op": "config", "t": 1000, "config": {"version": 1}},
            {"op": "summary", "t": 100, "summary": {"a": 1, "b": 2}},
            {"op": "finish", "t": 101, "status": "failed"},
        ],
    )
    put(
        store,
        "meta",
        [
            {"op": "start", "t": 200, "name": "resumed"},
            {"op": "config", "t": 200, "config": {"version": 2}},
            {"op": "summary", "t": 201, "summary": {"a": 3}},
            {"op": "finish", "t": 202, "status": "finished"},
        ],
        attempt=2,
    )
    stats = {
        "op": "stats",
        "t": 200,
        "records": 8,
        "dropped": {"keys": 1, "rate": 2, "invalid": 3, "queue": 4},
        "spilled": 2,
    }
    put(store, "meta", [stats], seq=1)
    put(store, "meta", [dict(stats, t=201, records=10)], seq=2)
    put(store, "meta", [dict(stats, records=5)], writer="aaaaaaaaaaaa")
    index.scan(store)
    detail = index.run_detail("org", "project", "run")
    assert detail["name"] == "resumed"
    assert detail["workload_id"] == "wl-1"
    assert detail["attempts"] == 2
    assert detail["config"] == {"version": 2}
    assert detail["summary"] == {"a": 3, "b": 2}
    assert detail["status"] == "finished"
    assert detail["stats"] == {"records": 15, "dropped": {"keys": 2, "rate": 4, "invalid": 6, "queue": 8}, "spilled": 4}
    assert detail["attempt_list"][0]["status"] == "failed"


@pytest.mark.parametrize("status", ["finished", "failed", "aborted", "running", "unknown"])
def test_status_uses_latest_attempt(tmp_path: Path, status: str) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "meta", [{"op": "finish", "t": 100, "status": "finished"}])
    t = time.time() if status == "running" else 200
    records = [{"op": "start", "t": t}]
    if status in {"finished", "failed", "aborted"}:
        records.append({"op": "finish", "t": t + 1, "status": status})
    put(store, "meta", records, attempt=2)
    index.scan(store)
    assert index.run_detail("org", "project", "run")["status"] == status
    assert len(index.list_runs("org", "project", status=status)) == 1
    assert not index.list_runs("org", "project", status="not-a-status")


def test_downsampling_nonfinite_and_named_axes(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    values = [1, "nan", 3, "inf", 5, "-inf"]
    records = [scalar(i, value, t=100 + i, axes={"frames": i * 10} if i != 2 else {}) for i, value in enumerate(values)]
    put(store, "scalars", records)
    index.scan(store)
    result = index.series("org", "project", "run", ["loss"], points=3)["series"][0]
    assert result["downsampled"]
    assert result["total"] == 6
    assert result["nonfinite"] == 3
    assert result["points"] == [[0, 1, 1, 1], [2, 3, 3, 3], [4, 5, 5, 5]]
    raw = index.series("org", "project", "run", ["loss"])["series"][0]
    assert not raw["downsampled"]
    assert raw["points"][1] == [1, None, None, None]
    timed = index.series("org", "project", "run", ["loss"], x="time")["series"][0]
    assert timed["points"][0] == [100, 1, 1, 1]
    custom = index.series("org", "project", "run", ["loss"], x="frames")["series"][0]
    assert [point[0] for point in custom["points"]] == [0, 10, 30, 40, 50]
    assert custom["total"] == 5
    assert index.run_detail("org", "project", "run")["axes"] == ["frames"]


def test_uneven_bucket_math_and_all_nonfinite_bucket(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "scalars", [scalar(i, v) for i, v in enumerate([1, 3, 5, 7, 9, "nan", "inf"])])
    index.scan(store)
    result = index.series("org", "project", "run", ["loss"], points=3)["series"][0]
    assert result["points"] == [[0, 2, 1, 3], [2, 6, 5, 7], [4, 9, 9, 9]]
    all_bad = index.series("org", "project", "run", ["loss"], points=6)["series"][0]
    assert all_bad["points"][-1] == [5, None, None, None]


def test_scope_sorting_limits_and_concurrent_reads(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    for i in range(3):
        put(store, "scalars", [scalar(0, i, t=100 + i)], run=f"run{i}")
    index.scan(store)
    assert [r["run_id"] for r in index.list_runs("org", "project", limit=2)] == ["run2", "run1"]
    assert index.list_runs("other", "project") == []
    assert index.run_detail("org", "project", "absent") is None
    assert index.series("org", "project", "absent", ["loss"]) is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: index.run_detail("org", "project", "run1"), range(20)))
    assert all(r["run_id"] == "run1" for r in results)


def test_invalid_deflate_payload_does_not_interrupt_scan(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    broken = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff" + b"\xff" * 20
    store.put(f"org/project/run/scalars/{SegmentName(1, 0, 'bbbbbbbbbbbb', 0).filename}", broken)
    put(store, "scalars", [scalar(2, 3)], seq=1)
    assert index.scan(store).errors == 1
    assert index.series("org", "project", "run", ["loss"])["series"][0]["points"] == [[2, 3, 3, 3]]


def test_empty_scalar_record_still_updates_run_time_step_and_axes(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    now = time.time()
    put(store, "scalars", [{"step": 4, "t": now, "v": {}, "x": {"frames": 100}}])
    index.scan(store)
    detail = index.run_detail("org", "project", "run")
    assert detail["status"] == "running"
    assert detail["last_step"] == 4
    assert detail["updated_at"] == now
    assert detail["axes"] == ["frames"]
    assert detail["keys_count"] == 0


def test_later_attempt_identity_survives_clock_rollback(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "meta", [{"op": "start", "t": 1000, "name": "old", "workload_id": "wl-1"}])
    put(store, "meta", [{"op": "start", "t": 200, "name": "new"}], attempt=2)
    index.scan(store)
    detail = index.run_detail("org", "project", "run")
    assert detail["name"] == "new"
    assert detail["workload_id"] == "wl-1"


@pytest.mark.parametrize("points", [0, -1, 5001])
def test_series_rejects_invalid_limits(tmp_path: Path, points: int) -> None:
    index = TrackingIndex(tmp_path / "index.sqlite3")
    with pytest.raises(ValueError):
        index.series("org", "project", "run", ["loss"], points=points)


def test_latest_metrics_prioritizes_headline_scalars_over_per_parameter_norms(tmp_path: Path) -> None:
    """Hundreds of grad_norm/parameters/* keys must never starve train/eval/rl scalars."""
    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    values: dict[str, float] = {
        f"grad_norm/parameters/model.layers.{i:03d}.mlp.weight": 0.01 * (i + 1) for i in range(300)
    }
    values["train/loss"] = 1.42
    values["eval/loss"] = 1.55
    values["val/loss"] = 1.49
    values["rl/reward_mean"] = 0.87
    values["train/learning_rate"] = 2e-5
    put(store, "scalars", [{"step": 10, "t": 1000.0, "v": values, "x": {}}], run="big-llm")
    index.scan(store)

    runs = index.list_runs("org", "project")
    assert len(runs) == 1
    latest = runs[0]["latest_metrics"]
    assert len(latest) == 256
    assert latest["train/loss"] == pytest.approx(1.42)
    assert latest["eval/loss"] == pytest.approx(1.55)
    assert latest["val/loss"] == pytest.approx(1.49)
    assert latest["rl/reward_mean"] == pytest.approx(0.87)
    assert latest["train/learning_rate"] == pytest.approx(2e-5)


def _sample_hist(step: int, *, t: float) -> dict[str, object]:
    return {
        "step": step,
        "t": t,
        "key": "weights/grad",
        "edges": [0.0, 1.0],
        "counts": [3],
        "n": 3,
        "under": 0,
        "over": 0,
        "nonfinite": 0,
        "min": 0.1,
        "max": 0.9,
        "mean": 0.5,
        "std": 0.2,
        "x": {},
    }


def _sample_episode(step: int | None, *, t: float) -> dict[str, object]:
    return {
        "step": step,
        "t": t,
        "kind": "train",
        "ret": 1.5,
        "length": 4,
        "success": True,
        "env": "grid",
        "actor": "worker-0",
        "seed": None,
        "policy_version": None,
        "learner_version": None,
        "checkpoint": None,
        "x": {},
        "extra": {},
    }


def _sample_completion(step: int, *, t: float) -> dict[str, object]:
    return {
        "step": step,
        "t": t,
        "group": "group-1",
        "prompt": "Solve 1+1",
        "answer": "2",
        "policy_version": 1,
        "responses": [
            {
                "text": "2",
                "reward": 1.0,
                "rewards": {"acc": 1.0},
                "advantage": 0.5,
                "tokens": 1,
                "kl": 0.0,
                "truncated": False,
            }
        ],
    }


def test_record_stats_query_plans_never_scan_record_tables(tmp_path: Path) -> None:
    """Pushed-down record-stats queries must SEARCH every record table via index, never SCAN."""

    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "scalars", [scalar(1, 0.5, t=100.0)], run="r1")
    put(store, "hist", [_sample_hist(2, t=101.0)], run="r1")
    put(store, "episodes", [_sample_episode(3, t=102.0)], run="r1")
    put(store, "completions", [_sample_completion(4, t=103.0)], run="r1")
    assert index.scan(store).errors == 0

    with index._read_connection() as db:
        for label, sql, params in (
            ("run_detail", _RUN_RECORD_STATS_SQL, ("org", "project", "r1") * len(_RECORD_STATS_TABLES)),
            ("list_runs", _PROJECT_RECORD_STATS_SQL, ("org", "project") * len(_RECORD_STATS_TABLES)),
        ):
            details = [row["detail"] for row in db.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
            joined = "\n".join(details)
            for table in _RECORD_STATS_TABLES:
                assert f"SCAN {table}" not in joined, f"{label} unexpectedly scanned {table}:\n{joined}"
                assert f"sqlite_autoindex_{table}_1" in joined, f"{label} did not use PK index on {table}:\n{joined}"
            assert "SEARCH s USING INDEX segments_scope" in joined, f"{label} missed segments_scope:\n{joined}"


def test_list_runs_matches_run_detail_summary_fields_across_multi_attempt_multi_stream_runs(tmp_path: Path) -> None:
    """Bulk list_runs() must be bit-identical to run_detail() summary fields across all edge cases."""

    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    now = time.time()

    # Run 1: multi-attempt, multi-rank, all 4 streams, all-NaN metric, >256 metrics, immutable owner/visibility.
    put(
        store,
        "meta",
        [
            {
                "op": "start",
                "t": 100.0,
                "name": "initial",
                "group": "g1",
                "tags": ["rl"],
                "workload_id": "wl-42",
                "owner": "alice",
                "visibility": "private",
                "experiment": "exp-1",
            },
            {"op": "config", "t": 101.0, "config": {"lr": 1e-4}},
            {"op": "summary", "t": 102.0, "summary": {"a": 1, "b": 2}},
            {"op": "finish", "t": 105.0, "status": "failed"},
        ],
        run="multi",
        attempt=1,
    )
    put(
        store,
        "meta",
        [
            {
                "op": "start",
                "t": 200.0,
                "name": "resumed",
                "owner": "mallory",
                "visibility": "team",
                "tags": ["rl", "v2"],
            },
            {"op": "finish", "t": 250.0, "status": "finished", "summary": {"a": 9}},
        ],
        run="multi",
        attempt=2,
    )
    many_metrics: dict[str, object] = {f"grad_norm/parameters/p{i:03d}": 0.1 * i for i in range(280)}
    many_metrics["train/loss"] = 0.75
    many_metrics["eval/acc"] = 0.91
    many_metrics["nan_only_metric"] = "nan"
    put(store, "scalars", [{"step": 5, "t": 103.0, "v": many_metrics, "x": {}}], run="multi", attempt=1, rank=0)
    put(store, "scalars", [{"step": 10, "t": 210.0, "v": {"train/loss": 9.99}, "x": {}}], run="multi", attempt=2, rank=1)
    put(store, "hist", [_sample_hist(12, t=220.0)], run="multi", attempt=2)
    put(store, "episodes", [_sample_episode(None, t=225.0)], run="multi", attempt=2)
    put(store, "completions", [_sample_completion(15, t=230.0)], run="multi", attempt=2)

    # Run 2: content-only active run (no scalars, null-step episode + stepped completion).
    put(store, "episodes", [_sample_episode(None, t=now - 5.0)], run="active-rich", attempt=1)
    put(store, "completions", [_sample_completion(7, t=now - 2.0)], run="active-rich", attempt=1)

    # Run 3: corrupt-only run (segment exists, zero metadata/records).
    store.put(f"org/project/corrupt-only/scalars/{SegmentName(1, 0, 'bbbbbbbbbbbb', 0).filename}", b"not-gzip")

    # Distractor in another project must not leak into org/project.
    store.put(
        f"org/other-project/foreign/scalars/{SegmentName(1, 0, 'bbbbbbbbbbbb', 0).filename}",
        encode_segment([scalar(99, 1.0, t=now)]),
    )

    assert index.scan(store).errors == 1
    listed = index.list_runs("org", "project")
    assert [r["run_id"] for r in listed] == ["active-rich", "multi", "corrupt-only"]

    for summary in listed:
        detail = index.run_detail("org", "project", summary["run_id"])
        assert detail is not None
        projected = {key: detail[key] for key in summary}
        assert summary == projected
        assert list(summary["latest_metrics"].items()) == list(detail["latest_metrics"].items())

    multi = next(r for r in listed if r["run_id"] == "multi")
    assert multi["attempts"] == 2
    assert multi["last_step"] == 15
    assert multi["keys_count"] == 283  # includes nan_only_metric even though latest_scalars omits nonfinite
    assert len(multi["latest_metrics"]) == 256
    assert multi["latest_metrics"]["train/loss"] == pytest.approx(0.75)  # rank 0 wins over rank 1
    assert multi["owner"] == "alice"
    assert multi["visibility"] == "private"
    assert multi["summary"] == {"a": 9, "b": 2}
    assert [r["run_id"] for r in index.list_runs("org", "project", status="running")] == ["active-rich"]
    assert [r["run_id"] for r in index.list_runs("org", "project", limit=2)] == ["active-rich", "multi"]


def test_file_backed_wal_reads_do_not_block_when_write_lock_is_held(tmp_path: Path) -> None:
    """File-backed WAL read methods must proceed while self._lock and a write txn are held."""

    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(tmp_path / "index.sqlite3")
    put(store, "meta", [{"op": "start", "t": 100.0, "name": "wal-run", "owner": "alice", "visibility": "shared"}])
    put(store, "scalars", [scalar(1, 2.5, t=101.0)])
    put(store, "hist", [_sample_hist(1, t=102.0)])
    put(store, "episodes", [_sample_episode(1, t=103.0)])
    put(store, "completions", [_sample_completion(1, t=104.0)])
    assert index.scan(store).errors == 0

    # Confirm _read_connection() rejects writes at the SQLite layer.
    with index._read_connection() as ro_db, pytest.raises(sqlite3.OperationalError):
        ro_db.execute("DELETE FROM segments")

    lock_held = threading.Event()
    release_lock = threading.Event()
    uncommitted_seg = f"org/project/in-flight/meta/{SegmentName(1, 0, 'cccccccccccc', 0).filename}"

    def writer() -> None:
        with index._connection() as db:
            db.execute(
                "INSERT INTO segments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (uncommitted_seg, "org", "project", "in-flight", "meta", 1, 0, "cccccccccccc", 0, None),
            )
            lock_held.set()
            assert release_lock.wait(timeout=5.0)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        assert lock_held.wait(timeout=2.0)

        def run_all_reads() -> tuple[object, ...]:
            return (
                index.scan_state(),
                index.list_runs("org", "project"),
                index.run_detail("org", "project", "run"),
                index.run_access_metadata("org", "project", "run"),
                index.series("org", "project", "run", ["loss"]),
                index.histograms("org", "project", "run", "weights/grad"),
                index.episodes("org", "project", "run"),
                index.completions("org", "project", "run"),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run_all_reads)
            f2 = pool.submit(run_all_reads)
            r1 = f1.result(timeout=2.0)
            r2 = f2.result(timeout=2.0)

        for state, runs, detail, access, series, hists, eps, comps in (r1, r2):
            assert state["indexed_segments"] == 5
            assert [r["run_id"] for r in runs] == ["run"]
            assert detail["name"] == "wal-run"
            assert access == {"owner": "alice", "visibility": "shared", "workload_id": None}
            assert series["series"][0]["points"] == [[1, 2.5, 2.5, 2.5]]
            assert hists["total"] == 1
            assert eps["total"] == 1
            assert comps["total"] == 1
    finally:
        release_lock.set()
        thread.join(timeout=5.0)

    # Once the writer commits and releases, subsequent readers immediately observe the new segment.
    assert index.scan_state()["indexed_segments"] == 6
    assert {r["run_id"] for r in index.list_runs("org", "project")} == {"run", "in-flight"}


def test_in_memory_index_read_connection_remains_thread_safe(tmp_path: Path) -> None:
    """In-memory TrackingIndex keeps sharing its single connection safely under self._lock."""

    store = LocalTrackingStore(tmp_path / "store")
    index = TrackingIndex(":memory:")
    put(store, "meta", [{"op": "start", "t": 100.0, "name": "mem-run"}])
    put(store, "scalars", [scalar(0, 1.25, t=101.0)])
    put(store, "completions", [_sample_completion(1, t=102.0)])
    assert index.scan(store).errors == 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: (
                    index.list_runs("org", "project")[0]["run_id"],
                    index.run_detail("org", "project", "run")["name"],
                    index.completions("org", "project", "run")["total"],
                ),
                range(16),
            )
        )
    assert all(item == ("run", "mem-run", 1) for item in results)


def test_run_metrics_covering_index_and_full_or_partial_backfill(tmp_path: Path) -> None:
    """run_metrics serves keys_count/keys from its covering PK and backfills full or partial gaps."""

    store = LocalTrackingStore(tmp_path / "store")
    db_path = tmp_path / "index.sqlite3"
    index = TrackingIndex(db_path)
    put(
        store,
        "scalars",
        [{"step": 1, "t": 100.0, "v": {"train/loss": 1.2, "nan_only": "nan", "inf_only": "inf"}, "x": {}}],
        run="run-a",
    )
    put(
        store,
        "scalars",
        [{"step": 1, "t": 101.0, "v": {"eval/acc": 0.8}, "x": {}}],
        run="run-b",
    )
    put(store, "scalars", [{"step": 1, "t": 102.0, "v": {}, "x": {}}], run="run-empty")
    assert index.scan(store).errors == 0

    # Verify covering index plans for both list_runs keys_count and run_detail keys (zero scalars scan).
    with index._read_connection() as db:
        list_plan = "\n".join(
            row["detail"]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT run, COUNT(*) AS keys_count FROM run_metrics "
                "WHERE org = ? AND project = ? GROUP BY run",
                ("org", "project"),
            )
        )
        detail_plan = "\n".join(
            row["detail"]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT metric FROM run_metrics "
                "WHERE org = ? AND project = ? AND run = ? ORDER BY metric",
                ("org", "project", "run-a"),
            )
        )
    assert "SEARCH run_metrics USING COVERING INDEX sqlite_autoindex_run_metrics_1" in list_plan
    assert "TEMP B-TREE" not in list_plan
    assert "SEARCH run_metrics USING COVERING INDEX sqlite_autoindex_run_metrics_1" in detail_plan
    assert "TEMP B-TREE" not in detail_plan

    expected_list = index.list_runs("org", "project")
    expected_a = index.run_detail("org", "project", "run-a")
    expected_b = index.run_detail("org", "project", "run-b")
    assert expected_a is not None and expected_a["keys"] == ["inf_only", "nan_only", "train/loss"]
    assert expected_a["keys_count"] == 3
    assert expected_b is not None and expected_b["keys"] == ["eval/acc"]
    assert {r["run_id"]: r["keys_count"] for r in expected_list} == {"run-a": 3, "run-b": 1, "run-empty": 0}

    # Full backfill: simulate reopening a pre-existing DB created before run_metrics existed.
    with index._connection() as db:
        db.execute("DELETE FROM run_metrics")
    reopened_full = TrackingIndex(db_path)
    assert reopened_full.list_runs("org", "project") == expected_list
    assert reopened_full.run_detail("org", "project", "run-a") == expected_a
    assert reopened_full.run_detail("org", "project", "run-b") == expected_b

    # Partial backfill: drop run_metrics for only run-a while run-b remains populated.
    with reopened_full._connection() as db:
        db.execute("DELETE FROM run_metrics WHERE run = 'run-a'")
    reopened_partial = TrackingIndex(db_path)
    assert reopened_partial.list_runs("org", "project") == expected_list
    assert reopened_partial.run_detail("org", "project", "run-a") == expected_a
    assert reopened_partial.run_detail("org", "project", "run-b") == expected_b
