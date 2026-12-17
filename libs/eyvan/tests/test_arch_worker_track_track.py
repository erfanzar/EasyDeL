# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted regression tests for consolidated/optimized ``eyvan.track`` client and tracker."""

from __future__ import annotations

import concurrent.futures
import math
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eyvan.track import EyvanTracker, TrackLimits, start
from eyvan.track import _format as fmt
from eyvan.track import _tracker as et
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker.index import TrackingIndex


def _scope_store(tmp_path: Path, org: str = "acme", project: str = "proj") -> tuple[LocalTrackingStore, str]:
    root = tmp_path / "store"
    return LocalTrackingStore(root), str(root / org / project)


def test_run_log_fast_path_overflow_mutation_and_key_cap(tmp_path: Path) -> None:
    store, scoped_uri = _scope_store(tmp_path)
    run = start(
        "fast-path",
        run_id="run-fast-1",
        uri=scoped_uri,
        limits=TrackLimits(max_keys=3, max_records_per_s=10_000),
        environment={},
    )
    payload = {"loss": 1.5, "acc": 0.75}
    run.log(payload, step=0, axes={"tokens": 100.0})
    # Mutating caller dict immediately after log must not alter buffered record.
    payload["loss"] = -999.0
    # Warm fast-path dict with finite floats, then overflowing finite float sum, then non-finite.
    run.log({"loss": 1.25, "acc": 0.8}, step=1, axes={"tokens": 200.0})
    run.log({"loss": 1e308, "acc": 1e308}, step=2, axes={"tokens": 300})
    run.log({"loss": math.nan, "acc": math.inf, "lr": -math.inf}, step=3, axes={"tokens": math.nan})
    # Fourth key exceeds max_keys=3 and must be counted as dropped while existing keys keep logging.
    run.log({"loss": 0.5, "extra_over_cap": 1.0}, step=4)
    assert run.finish()

    assert run.stats()["dropped"]["keys"] == 1
    assert run.stats()["dropped"]["invalid"] == 1

    with TrackingIndex(tmp_path / "idx.sqlite3") as idx:
        res = idx.scan(store)
        assert res.errors == 0
        s = idx.series("acme", "proj", "run-fast-1", ["loss", "acc", "lr"], points=100)
        assert s is not None
        loss_pts = s["series"][0]["points"]
        assert [p[0] for p in loss_pts] == [0, 1, 2, 3, 4]
        assert loss_pts[0][1] == pytest.approx(1.5)
        assert loss_pts[1][1] == pytest.approx(1.25)
        assert loss_pts[2][1] == pytest.approx(1e308)
        assert loss_pts[3][1] is None
        assert loss_pts[4][1] == pytest.approx(0.5)
        detail = idx.run_detail("acme", "proj", "run-fast-1")
        assert detail is not None
        assert "extra_over_cap" not in detail["keys"]
        assert detail["axes"] == ["tokens"]


def test_run_log_inactive_rank_validates_and_writes_nothing(tmp_path: Path) -> None:
    store, scoped_uri = _scope_store(tmp_path)
    run = start(
        "inactive",
        run_id="run-rank1",
        uri=scoped_uri,
        ranks="zero",
        episode_ranks="zero",
        environment={"EYVAN_DISTRIBUTED_PROCESS_ID": "1"},
    )
    assert not run.active
    with pytest.raises(ValueError):
        run.log({"bad key!": 1.0}, step=0)
    with pytest.raises(ValueError):
        run.log({"ok": 1.0}, step=-1)
    with pytest.raises(ValueError):
        run.log({"ok": 1.0}, step=0, axes={"bad axis!": 1.0})
    run.log({"ok": 1.0}, step=0, axes={"wall_s": 1.0})
    assert run.finish()
    assert store.list() == []


def test_tracker_log_metrics_fast_path_bounded_caches_and_clear(tmp_path: Path) -> None:
    _, scoped_uri = _scope_store(tmp_path)
    et.clear_auto_caches()
    tracker = EyvanTracker(uri=scoped_uri, project="proj", name="cache-test", report_progress=False, environment={})
    try:
        # Warm clean key cache + verify sanitized unsafe keys are never added to _clean_keys.
        tracker.log_metrics({"train/loss": 2.0, "bad key!": 3.0}, step=0)
        assert "train/loss" in tracker._clean_keys
        assert "bad key!" not in tracker._clean_keys

        # Steady-state fast path on plain dict[str, float] with clean keys.
        d = {"train/loss": 1.0}
        tracker.log_metrics(d, step=1)
        d["train/loss"] = -123.0

        # Ensure _clean_keys stays strictly bounded under heavy key churn.
        churn = {f"m/k_{i}": float(i) for i in range(4500)}
        tracker.log_metrics(churn, step=2)
        assert len(tracker._clean_keys) <= 4096
        assert et._sanitize_str_key.cache_info().currsize > 0
    finally:
        tracker.close()

    et.clear_auto_caches()
    assert et._sanitize_str_key.cache_info().currsize == 0


def test_index_batched_scan_corrupt_isolation_axes_backfill_and_series_paths(tmp_path: Path) -> None:
    store, scoped_uri = _scope_store(tmp_path)
    # Attempt 1: monotonic steps 0..4 with special custom axis name + large values for overflow mean test.
    r1 = start("m", run_id="run-multi", uri=scoped_uri, environment={"EYVAN_ATTEMPT": "1"})
    for step in range(5):
        r1.log(
            {"loss": 10.0 - step, "huge": 1e308},
            step=step,
            axes={"train/wall-s.v1": float(step * 10)},
        )
    r1.episode(1.0, 4, success=True, step=4, axes={"env_turns": 4.0})
    r1.histogram("grad", values=[0.1, 0.2, 0.3], step=4)
    r1.completions("hello", ["world"], rewards=[1.0], step=4)
    assert r1.finish()

    # Inject a corrupt segment in the same run alongside valid attempt 2 overwriting steps 3..4.
    corrupt_key = "acme/proj/run-multi/scalars/a0001-r0000-deadbeefcafe-00000099.ndjson.gz"
    store.put(corrupt_key, b"not-valid-gzip-bytes")

    r2 = start("m", run_id="run-multi", uri=scoped_uri, environment={"EYVAN_ATTEMPT": "2"})
    for step in (3, 4, 5):
        r2.log({"loss": 100.0 + step, "huge": 1e308}, step=step, axes={"train/wall-s.v1": float(step * 10)})
    assert r2.finish()

    db_path = tmp_path / "index.sqlite3"
    with TrackingIndex(db_path) as idx:
        res1 = idx.scan(store)
        assert res1.errors == 1
        assert res1.ingested_segments >= 5
        # Idempotent second scan ingests nothing new.
        res2 = idx.scan(store)
        assert res2.ingested_segments == 0
        assert res2.errors == 0

        # Multi-attempt overwrite + custom quoted JSON axis + replayed history.
        ser = idx.series("acme", "proj", "run-multi", ["loss"], x="train/wall-s.v1", include_replayed=True)
        assert ser is not None
        s0 = ser["series"][0]
        assert [(p[0], p[1]) for p in s0["points"]] == [
            (0.0, 10.0),
            (10.0, 9.0),
            (20.0, 8.0),
            (30.0, 103.0),
            (40.0, 104.0),
            (50.0, 105.0),
        ]
        assert len(s0["replayed"]) == 1
        assert s0["replayed"][0]["attempt"] == 1
        assert s0["replayed"][0]["points"] == [[30.0, 7.0], [40.0, 6.0]]

        # Overflowing bucket sum must fall back to overflow-safe mean instead of inf.
        huge = idx.series("acme", "proj", "run-multi", ["huge"], points=2)
        assert huge is not None
        for pt in huge["series"][0]["points"]:
            assert math.isfinite(pt[1]) and pt[1] == pytest.approx(1e308)

        detail = idx.run_detail("acme", "proj", "run-multi")
        assert detail is not None
        assert detail["axes"] == ["train/wall-s.v1"]
        assert len(detail["errors"]) == 1 and detail["errors"][0]["segment"] == corrupt_key

    # Wipe axes_keys to simulate legacy DB and verify reopen backfills it cleanly.
    with sqlite3.connect(db_path) as raw_db:
        raw_db.execute("UPDATE segment_record_stats SET axes_keys = NULL")
        raw_db.commit()
    with TrackingIndex(db_path) as idx2:
        detail2 = idx2.run_detail("acme", "proj", "run-multi")
        assert detail2 is not None
        assert detail2["axes"] == ["train/wall-s.v1"]


def test_series_single_attempt_out_of_order_fallback(tmp_path: Path) -> None:
    store, _ = _scope_store(tmp_path)
    seg_key = f"acme/proj/run-ooo/scalars/{fmt.SegmentName(1, 0, 'abcdef012345', 0).filename}"
    recs = [
        {"step": 5, "t": 1.0, "v": {"x": 5.0}},
        {"step": 2, "t": 2.0, "v": {"x": 2.0}},
        {"step": 5, "t": 3.0, "v": {"x": 55.0}},
    ]
    store.put(seg_key, fmt.encode_segment(recs))
    with TrackingIndex(tmp_path / "ooo.sqlite3") as idx:
        assert idx.scan(store).errors == 0
        ser = idx.series("acme", "proj", "run-ooo", ["x"])
        assert ser is not None
        # Later line at step 5 wins and points are strictly ordered by step.
        assert [(p[0], p[1]) for p in ser["series"][0]["points"]] == [(2, 2.0), (5, 55.0)]


def test_tracking_index_pool_churn_and_clean_close(tmp_path: Path) -> None:
    store, scoped_uri = _scope_store(tmp_path)
    run = start("pool", run_id="run-pool", uri=scoped_uri, environment={})
    run.log({"loss": 1.0}, step=0)
    assert run.finish()

    idx = TrackingIndex(tmp_path / "pool.sqlite3", max_read_connections=4)
    assert idx.scan(store).errors == 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(idx.list_runs, "acme", "proj") for _ in range(32)]
        for fut in futs:
            assert len(fut.result()) == 1
    assert len(idx._read_pool) <= 4
    idx.close()
    assert len(idx._read_pool) == 0
    with pytest.raises(sqlite3.ProgrammingError):
        idx.list_runs("acme", "proj")


def test_client_package_remains_stdlib_only() -> None:
    code = (
        "import sys, eyvan.track; "
        "banned = ('fastapi', 'httpx', 'pydantic', 'sqlalchemy', 'starlette', 'uvicorn', 'eyvan.track.tracker'); "
        "bad = [m for m in banned if m in sys.modules]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_easydel_tracker_contract_symbols_present() -> None:
    required_mod: tuple[str, ...] = (
        "MAX_ROLLOUTS_PER_STEP",
        "MAX_COMPLETION_GROUPS_PER_STEP",
        "MAX_GROUP_SIZE",
        "MAX_ROLLOUT_STEPS",
        "MAX_TEXT_LEN",
        "MAX_OBS_PREVIEW_CHARS",
        "TABLE_MAX_ROWS",
        "TABLE_MAX_COLUMNS",
        "MAX_TAGS",
        "MAX_TAG_LEN",
        "MAX_NAME_LEN",
        "MAX_ENV_LEN",
        "MAX_INT64",
        "HISTOGRAM_MAX_SAMPLES",
        "_INIT_LOCK",
        "clear_auto_caches",
        "detect_gcp_context",
        "resolve_default_tracking_uri",
        "default_read_array",
        "in_workload_env",
        "sanitize_key",
        "sanitize_utf8_text",
        "clip_text",
        "sanitize_text_label",
        "select_rollout_sample_indices",
        "encode_action_labels",
        "sanitize_slug",
        "sanitize_tags",
        "to_scalar",
        "coerce_int",
        "coerce_sequence",
        "normalize_meta_value",
        "sanitize_axes",
        "sanitize_extra",
        "normalize_rollout_actions",
        "histogram_tuple_to_samples",
        "compute_icepop_active_ratios",
        "compute_per_episode_kl",
        "align_weighted_reward_components",
        "is_real_number",
        "close_run",
        "normalize_visibility",
        "EyvanTracker",
        "TrackedEpisode",
        "TrackedTurn",
    )
    for name in required_mod:
        assert hasattr(et, name), f"missing eyvan.track._tracker.{name}"

    required_hooks: tuple[str, ...] = (
        "enabled",
        "run",
        "active_run",
        "_read_array",
        "_check_init_failed",
        "_mark_init_failed",
        "_get_eyvan_track_module",
        "_get_progress_reporter",
        "_should_report_progress",
        "_is_rank_zero_for_progress",
        "_resolve_progress_total_steps",
        "_resolve_kl_estimator",
        "_register_finalizer",
        "_detach_finalizer",
        "_preflight_store_writable",
        "_log_active_banner",
        "_prepare_start_kwargs",
        "_emit_episode",
        "_emit_rollout",
        "_emit_completions",
        "_emit_histogram",
    )
    t: Any = EyvanTracker(enabled=False)
    for hook in required_hooks:
        assert hasattr(t, hook), f"missing EyvanTracker.{hook}"
