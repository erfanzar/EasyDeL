# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Raw scalar pages share one run-scoped SQLite snapshot with their revision."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eyvan.track._format import SegmentName, encode_segment
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex, create_tracker_app

_URL = "/api/v1/tracking/runs/run/samples"
_PARAMS = {"org_id": "org", "project_id": "project", "key": "train/loss"}


def _segment(attempt: int, rank: int, seq: int = 0) -> str:
    return f"org/project/run/scalars/{SegmentName(attempt, rank, 'bbbbbbbbbbbb', seq).filename}"


def test_scoped_raw_pages_and_access_headers(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    start = {"op": "start", "t": 1, "owner": "A B", "visibility": "private", "workload_id": "job"}
    store.put(_segment(1, 0).replace("/scalars/", "/meta/"), encode_segment([start]))
    a, b, c = _segment(1, 0), _segment(1, 2), _segment(2, 0)
    store.put(
        a,
        encode_segment(
            [
                {"step": 9, "t": 8.5, "v": {"train/loss": 1.25, "other": 99}},
                {"step": 9, "t": 7.5, "v": {"train/loss": "nan"}},
                {"step": 3, "t": 6, "v": {"train/loss": 0}},
            ]
        ),
    )
    store.put(b, encode_segment([{"step": 9, "t": 4, "v": {"train/loss": "-inf"}}]))
    store.put(c, encode_segment([{"step": 9, "t": 5, "v": {"train/loss": 2.5}}]))
    store.put(_segment(3, 0), b"corrupt")
    for scope in ("other/project/run", "org/other/run", "org/project/other"):
        store.put(a.replace("org/project/run", scope), encode_segment([{"step": 1, "t": 1, "v": {"train/loss": 42}}]))
    revision = hashlib.sha256(f"{a}\n{b}\n{c}\n".encode()).hexdigest()
    with (
        TrackingIndex(tmp_path / "index.db") as index,
        TestClient(create_tracker_app(store, index, token="token")) as client,
    ):
        assert client.get(_URL, params=_PARAMS).status_code == 401
        client.headers["Authorization"] = "Bearer token"
        assert client.get(_URL, params={**_PARAMS, "project_id": "missing"}).status_code == 404
        first = client.get(_URL, params={**_PARAMS, "limit": 2})
        assert first.status_code == 200
        assert first.headers["X-Eyvan-Run-Owner"] == "A%20B"
        assert first.headers["X-Eyvan-Run-Visibility"] == "private"
        assert first.headers["X-Eyvan-Workload-Id"] == "job"
        assert first.json() == {
            "run_id": "run",
            "key": "train/loss",
            "offset": 0,
            "revision": revision,
            "samples": [[1, 0, 9, 8.5, 1.25], [1, 0, 9, 7.5, None]],
            "has_more": True,
        }
        second = client.get(_URL, params={**_PARAMS, "limit": 3, "offset": 2}).json()
        assert second == {
            **first.json(),
            "offset": 2,
            "has_more": False,
            "samples": [[1, 0, 3, 6, 0], [1, 2, 9, 4, None], [2, 0, 9, 5, 2.5]],
        }
        missing = client.get(_URL, params={**_PARAMS, "key": "unknown"}).json()
        assert missing == {**first.json(), "key": "unknown", "samples": [], "has_more": False}
        late = _segment(1, 0, 1)
        store.put(late, encode_segment([{"step": 1, "t": 1, "v": {"other": 12}}]))
        assert index.scan(store).ingested_segments == 1
        updated = client.get(_URL, params={**_PARAMS, "limit": 2}).json()
        assert updated == {**first.json(), "revision": hashlib.sha256(f"{a}\n{late}\n{b}\n{c}\n".encode()).hexdigest()}


@pytest.mark.parametrize("endpoint", ["", "/samples", "/series"])
def test_access_headers_use_the_same_snapshot_as_the_run(tmp_path: Path, endpoint: str) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    meta = _segment(1, 0).replace("/scalars/", "/meta/")
    start = {"op": "start", "t": 2, "owner": "first", "visibility": "private", "workload_id": "old"}
    store.put(meta, encode_segment([start]))
    store.put(_segment(1, 0), encode_segment([{"step": 1, "t": 3, "v": {"train/loss": 1}}]))
    path = tmp_path / "index.db"
    with (
        TrackingIndex(path, max_read_connections=1) as index,
        TrackingIndex(path) as writer,
        TestClient(create_tracker_app(store, index, scan_interval_s=3600)) as client,
    ):
        delayed = dict(start, t=1, owner="second", visibility="team", workload_id="new")
        store.put(_segment(1, 0, 1).replace("/scalars/", "/meta/"), encode_segment([delayed]))
        scans = []

        def scan_after_read(sql: str) -> None:
            if sql == "ROLLBACK" and not scans:
                scans.append(writer.scan(store).ingested_segments)

        with index._read_connection() as db:
            pass
        db.set_trace_callback(scan_after_read)
        url = _URL.removesuffix("/samples") + endpoint
        first = client.get(url, params=_PARAMS)
        db.set_trace_callback(None)
        assert scans == [1] and first.status_code == 200
        assert first.headers["X-Eyvan-Run-Visibility"] == "private"
        assert first.headers["X-Eyvan-Run-Owner"] == "first"
        assert first.headers["X-Eyvan-Workload-Id"] == "old"
        second = client.get(url, params=_PARAMS)
        assert second.headers["X-Eyvan-Run-Visibility"] == "team"
        assert second.headers["X-Eyvan-Run-Owner"] == "second"
        assert second.headers["X-Eyvan-Workload-Id"] == "new"


@pytest.mark.parametrize("payload", ["{", "[]"])
def test_unreadable_start_never_defaults_to_team_visibility(tmp_path: Path, payload: str) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    start = {"op": "start", "t": 1, "owner": "alice", "visibility": "private"}
    store.put(_segment(1, 0).replace("/scalars/", "/meta/"), encode_segment([start]))
    store.put(_segment(1, 0), encode_segment([{"step": 1, "t": 2, "v": {"train/loss": 1}}]))
    path = tmp_path / "index.db"
    with (
        TrackingIndex(path) as index,
        TestClient(create_tracker_app(store, index, scan_interval_s=3600)) as client,
    ):
        with closing(sqlite3.connect(path)) as db, db:
            assert db.execute("UPDATE metadata SET payload=? WHERE op='start'", (payload,)).rowcount == 1
        for suffix in ("", "/run", "/run/samples"):
            answer = client.get("/api/v1/tracking/runs" + suffix, params=_PARAMS)
            assert answer.status_code == 500
            assert answer.json() == {"detail": "Tracking index query failed"}
            assert not any(key.startswith("x-eyvan-") for key in answer.headers)


def test_default_and_maximum_page_bounds(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    store.put(_segment(1, 0), encode_segment({"step": i, "t": i, "v": {"train/loss": i}} for i in range(101)))
    with TrackingIndex(":memory:") as index, TestClient(create_tracker_app(store, index)) as client:
        first = client.get(_URL, params=_PARAMS).json()
        assert len(first["samples"]) == 50 and first["has_more"] is True
        maximum = client.get(_URL, params={**_PARAMS, "limit": 100, "offset": 1}).json()
        assert len(maximum["samples"]) == 100 and maximum["has_more"] is False
        end = client.get(_URL, params={**_PARAMS, "offset": 2**53 - 1}).json()
        assert end == {**first, "samples": [], "offset": 2**53 - 1, "has_more": False}


def test_scan_between_reads_does_not_mix_revisions(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    data = encode_segment([{"step": 1, "t": 1, "v": {"loss": 2}}])
    store.put(_segment(1, 0), data)
    with TrackingIndex(tmp_path / "index.db") as index:
        index.scan(store)
        store.put(_segment(2, 0), data)
        scans = []

        def scan_before_page(sql: str) -> None:
            if "LIMIT 2 OFFSET 0" in sql:
                scans.append(index.scan(store).ingested_segments)

        with index._read_connection() as db:
            db.set_trace_callback(scan_before_page)
        page = index.samples("org", "project", "run", "loss", limit=1)
        db.set_trace_callback(None)
        assert scans == [1]
        assert page is not None and page["has_more"] is False
        assert page["revision"] == hashlib.sha256(f"{_segment(1, 0)}\n".encode()).hexdigest()
        next_page = index.samples("org", "project", "run", "loss", limit=1)
        assert next_page is not None and next_page["has_more"] is True
        assert next_page["revision"] != page["revision"]


@pytest.mark.parametrize(
    "query",
    [
        "",
        "key=bad%20metric",
        "key=a&key=b",
        "key=a&rank=1",
        "key=a&revision=abc",
        "key=a&limit=0",
        "key=a&limit=101",
        "key=a&limit=1.5",
        "key=a&limit=%2B1",
        "key=a&offset=-1",
        "key=a&offset=1.0",
        f"key=a&offset={2**53}",
    ],
)
def test_invalid_sample_query(tmp_path: Path, query: str) -> None:
    with (
        TrackingIndex(":memory:") as index,
        TestClient(create_tracker_app(LocalTrackingStore(tmp_path), index)) as client,
    ):
        assert client.get(f"{_URL}?org_id=org&project_id=project&{query}").status_code == 400
