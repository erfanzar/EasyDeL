# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation scores must stay bound to the original run scope and survive summary caps."""

from pathlib import Path

import pytest

from eyvan import track
from eyvan.track._format import SegmentName, encode_segment
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex


def _start_run(tmp_path: Path, workload: str | None, *, attempt: int, t: float, name: str) -> track.Run:
    environment = {"EYVAN_ATTEMPT": str(attempt)}
    if workload is not None:
        environment["EYVAN_WORKLOAD_ID"] = workload
    return track.start(
        name,
        run_id="run",
        store=LocalTrackingStore(tmp_path / "store" / "org" / "project"),
        environment=environment,
        spill_dir=tmp_path / "spill",
        clock=lambda: t,
        owner="alice",
        visibility="private",
    )


@pytest.mark.parametrize("original", ["workload-a", None])
def test_reused_run_cannot_rebind_existing_scores(tmp_path: Path, original: str | None) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        first = _start_run(tmp_path, original, attempt=1, t=100.0, name="first")
        first.log({"eval/a/score": 0.75}, step=1)
        first.summary(**{"eval/b/score": 0.5})
        assert first.finish()
        assert index.scan(store).errors == 0
        second = _start_run(tmp_path, "workload-b", attempt=1, t=200.0, name="second")
        assert second.finish()
        for ingest in (index.scan, index.rebuild):
            ingest(store)
            assert index.list_runs("org", "project", workload_id="workload-b") == []
            (listed,) = index.list_runs("org", "project", workload_id=original or "run")
            detail = index.run_detail("org", "project", "run")
            assert detail is not None
            for record in (listed, detail):
                assert record["workload_id"] == original
                assert record["latest_metrics"] == {"eval/a/score": 0.75}
                assert record["summary"] == {"eval/b/score": 0.5}
            assert index.run_access_metadata("org", "project", "run") == {
                "owner": "alice",
                "visibility": "private",
                "workload_id": original,
            }


@pytest.mark.parametrize("other_time", [50.0, 200.0])
def test_conflicting_writers_mark_mixed_aggregates_even_after_rebuild(tmp_path: Path, other_time: float) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        for i, (wid, t) in enumerate((("a", 100.0), ("b", other_time), ("a", 300.0)), start=1):
            run = _start_run(tmp_path, wid, attempt=1, t=t, name=wid)
            run.log({f"eval/{wid}/score": i / 4}, step=i)
            run.summary(**{f"eval/{wid}/summary": i / 5})
            assert run.finish()
            assert index.scan(store).errors == 0
        for ingest in (index.scan, index.rebuild):
            ingest(store)
            (listed,) = index.list_runs("org", "project")
            detail = index.run_detail("org", "project", "run")
            assert detail is not None
            for record in (listed, detail):
                assert record["attempts"] == 1 and record["workload_conflict"] is True


@pytest.mark.parametrize(
    "stream,event",
    [
        ("scalars", {"step": 4, "t": 5, "v": {"eval/a/score": 1}}),
        ("meta", {"op": "summary", "t": 5, "summary": {"eval/a/score": 1}}),
        ("meta", {"op": "finish", "t": 5, "status": "finished", "summary": {"eval/a/score": 1}}),
        ("meta", {"op": "config", "t": 5, "config": {"seed": 13}}),
    ],
)
def test_writer_start_is_scoped_by_run_attempt_rank_and_writer(tmp_path: Path, stream: str, event: dict) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    writer = "aaaaaaaaaaaa"
    start = encode_segment([{"op": "start", "t": 1, "workload_id": "a"}])
    for run, attempt, rank, token in (
        ("run", 1, 0, writer),
        ("run", 2, 1, writer),
        ("run", 2, 0, "bbbbbbbbbbbb"),
        ("other", 2, 0, writer),
    ):
        store.put(f"org/project/{run}/meta/{SegmentName(attempt, rank, token, 0).filename}", start)
    store.put(f"org/project/run/meta/{SegmentName(2, 0, writer, 0).filename}", b"corrupt")
    store.put(f"org/project/run/{stream}/{SegmentName(2, 0, writer, 1).filename}", encode_segment([event]))
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        for ingest in (index.scan, index.rebuild):
            assert ingest(store).errors == 1
            runs = {run["run_id"]: run for run in index.list_runs("org", "project")}
            assert "workload_conflict" not in runs["other"]
            assert runs["run"].get("workload_conflict") is True
            assert index.run_detail("org", "project", "run").get("workload_conflict") is True
        store.put(f"org/project/run/meta/{SegmentName(2, 0, writer, 2).filename}", start)
        assert index.scan(store).errors == 0
        assert "workload_conflict" not in index.run_detail("org", "project", "run")
        assert all("workload_conflict" not in run for run in index.list_runs("org", "project"))


@pytest.mark.parametrize("attempt", [1, 2])
def test_same_workload_can_resume_run_and_update_scores(tmp_path: Path, attempt: int) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        for i, current in enumerate((1, attempt), start=1):
            run = _start_run(tmp_path, "workload-a", attempt=current, t=100.0 * i, name=f"run-{i}")
            run.log({"eval/a/score": i / 4}, step=i)
            run.summary(**{"eval/b/score": i / 8})
            assert run.finish()
            assert index.scan(store).errors == 0
        (listed,) = index.list_runs("org", "project", workload_id="workload-a")
        assert listed["attempts"] == attempt
        assert "workload_conflict" not in listed
        assert listed["name"] == "run-2"
        assert listed["latest_metrics"] == {"eval/a/score": 0.5}
        assert listed["summary"] == {"eval/b/score": 0.25}


def test_legacy_start_without_workload_keeps_run_id_scope_across_clock_rollback(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    first = SegmentName(1, 0, "bbbbbbbbbbbb", 0).filename
    retry = SegmentName(2, 0, "aaaaaaaaaaaa", 0).filename
    store.put(f"org/project/run/meta/{first}", encode_segment([{"op": "start", "t": 100.0}]))
    later = encode_segment([{"op": "start", "t": 50.0, "workload_id": "other"}])
    store.put(f"org/project/run/meta/{retry}", later)
    store.put(f"org/other/run/meta/{first}", later)
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        assert index.scan(store).errors == 0
        assert index.list_runs("org", "project", workload_id="other") == []
        (legacy,) = index.list_runs("org", "project", workload_id="run")
        assert legacy["workload_id"] is None
        (independent,) = index.list_runs("org", "other", workload_id="other")
        assert independent["workload_id"] == "other"


@pytest.mark.parametrize("metric", ["score", "avg_at_k", "pass_rate", "pass_at_k", "acc_norm", "acc", "exact_match"])
def test_latest_metrics_keep_all_benchmark_scores(tmp_path: Path, metric: str) -> None:
    scores = {f"eval/task{i:02}/{metric}": i / 64 for i in range(64)}
    values = {
        f"eval/task{i:02}/{key}": 42.0 for i in range(64) for key in ("agg_tok_per_s", "duration_s", "samples", "tokens")
    }
    values.update(scores)
    latest = _latest_metrics(tmp_path, values)
    assert scores.items() <= latest.items()


def test_sparse_benchmark_gets_a_slot_before_duplicate_scores(tmp_path: Path) -> None:
    keys = ("score", "avg_at_k", "pass_rate", "pass_at_k", "acc_norm")
    values = {f"eval/task{i:02}/{key}": i / 64 for i in range(63) for key in keys}
    values["eval/task63/exact_match"] = 0.75
    latest = _latest_metrics(tmp_path, values)
    assert latest["eval/task63/exact_match"] == 0.75
    assert all(latest[f"eval/task{i:02}/score"] == i / 64 for i in range(63))
    assert "eval/task02/acc_norm" in latest
    assert "eval/task03/acc_norm" not in latest


def _latest_metrics(tmp_path: Path, values: dict[str, float]) -> dict[str, float]:
    store = LocalTrackingStore(tmp_path / "store")
    name = SegmentName(1, 0, "bbbbbbbbbbbb", 0).filename
    store.put(f"org/project/run/scalars/{name}", encode_segment([{"step": 1, "t": 100.0, "v": values}]))
    with TrackingIndex(tmp_path / "index.sqlite3") as index:
        index.scan(store)
        (listed,) = index.list_runs("org", "project")
        detail = index.run_detail("org", "project", "run")
    assert detail is not None
    latest = listed["latest_metrics"]
    assert latest == detail["latest_metrics"]
    assert len(latest) == 256
    return latest
