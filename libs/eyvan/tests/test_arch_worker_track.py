# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted regression, performance-path, contract, and resource-lifecycle tests
for Eyvan's consolidated worker runtime and experiment tracking stack.
"""

from __future__ import annotations

import ast
import io
import json
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

import eyvan.track as track
from eyvan.capacity.drivers.base import MutationContext, StaleMutationError
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker.index import TrackingIndex
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime import http_retry, log_records
from eyvan.worker.runtime.native_gang import NativeGangExecutor, NativeGangMember

_EYVAN_PKG = Path(__file__).resolve().parents[1] / "eyvan"
_STDLIB_MODULES = frozenset(sys.stdlib_module_names)


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_callable_shim_has_zero_eyvan_imports() -> None:
    shim = _EYVAN_PKG / "worker" / "runtime" / "callable_shim.py"
    roots = _imported_roots(shim)
    assert "eyvan" not in roots
    assert roots <= _STDLIB_MODULES | {"cloudpickle"}


def test_track_store_and_format_remain_stdlib_only() -> None:
    fmt_roots = _imported_roots(_EYVAN_PKG / "track" / "_format.py")
    assert fmt_roots <= _STDLIB_MODULES, f"track/_format.py imported non-stdlib: {sorted(fmt_roots - _STDLIB_MODULES)}"

    allowed_track_internal = {"eyvan.track._format", "eyvan.track._gcs", "eyvan.track._store"}
    for rel in ("_store.py", "_gcs.py"):
        mod_path = _EYVAN_PKG / "track" / rel
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root in _STDLIB_MODULES, f"track/{rel} imported non-stdlib: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                assert root in _STDLIB_MODULES or node.module in allowed_track_internal, (
                    f"track/{rel} imported disallowed module: {node.module}"
                )


def test_callable_protocol_keeps_standalone_import_boundary() -> None:
    proto = _EYVAN_PKG / "worker" / "runtime" / "callable_protocol.py"
    tree = ast.parse(proto.read_text(encoding="utf-8"), filename=str(proto))
    allowed_eyvan_leaves = {"http_retry", "plane_tls", "workspace", "callable_protocol", "_region_guard"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("eyvan")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("eyvan"):
            leaf = node.module.rsplit(".", 1)[-1]
            if leaf in allowed_eyvan_leaves:
                continue
            names = {alias.name for alias in node.names}
            assert names and names <= allowed_eyvan_leaves, (
                f"unexpected eyvan import in callable_protocol.py: from {node.module} import {sorted(names)}"
            )


def test_log_records_merge_pages_orders_timestamps_ties_and_none_fallback() -> None:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    r_none = log_records.LogRecord("no-ts", "stdout", None, "c0", rank=2)
    r_t1_r1 = log_records.LogRecord("t1-r1", "stdout", base + timedelta(seconds=1), "c1", rank=1)
    r_t1_r0 = log_records.LogRecord("t1-r0", "stderr", base + timedelta(seconds=1), "c2", rank=0)
    r_t0_r1 = log_records.LogRecord("t0-r1", "stdout", base, "c3", rank=1)

    merged_aware = log_records.merge_pages(
        {
            0: log_records.LogPage((r_t1_r0,), "c2"),
            1: log_records.LogPage((r_t1_r1, r_t0_r1), "c3"),
            2: log_records.LogPage(unavailable=True, detail="rank 2 offline"),
        }
    )
    assert [r.message for r in merged_aware.records] == ["t0-r1", "t1-r0", "t1-r1"]
    assert merged_aware.truncated_ranks == (2,)
    assert not merged_aware.unavailable

    merged_mixed = log_records.merge_pages(
        {
            0: log_records.LogPage((r_t1_r0,), "c2"),
            2: log_records.LogPage((r_none,), "c0"),
        }
    )
    assert [r.message for r in merged_mixed.records] == ["no-ts", "t1-r0"]


def test_parse_journal_json_handles_caches_byte_messages_chatter_and_malformed_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log_records, "_local_worker_address", lambda: None)
    lines = [
        "",
        "not json at all",
        json.dumps(
            {
                "MESSAGE": "first",
                "PRIORITY": "6",
                "__CURSOR": "c1",
                "__REALTIME_TIMESTAMP": "1700000000000000",
                "_PID": "101",
                "_HOSTNAME": "host-a",
            }
        ),
        "  "
        + json.dumps(
            {
                "MESSAGE": [104, 105],
                "PRIORITY": 3,
                "__CURSOR": "c2",
                "__REALTIME_TIMESTAMP": "1700000001000000",
                "_PID": "101",
                "_HOSTNAME": "host-a",
            }
        )
        + "  ",
        '{"MESSAGE": "Started foo.service.", "SYSLOG_IDENTIFIER": "systemd", "__CURSOR": "c3"}',
        json.dumps(
            {
                "MESSAGE": "pid-host-changed",
                "PRIORITY": "4",
                "__CURSOR": "c4",
                "__REALTIME_TIMESTAMP": "bad",
                "_PID": "202",
                "_HOSTNAME": "host-b",
            }
        ),
        '{"MESSAGE": "trailing garbage"} extra',
        '{"MESSAGE": "valid-after-bad", "_PID": "badpid", "_HOSTNAME": "host-b", "__CURSOR": "c5"}',
    ]
    page = log_records.parse_journal_json("\n".join(lines), rank=3)
    assert [r.message for r in page.records] == ["first", "hi", "pid-host-changed", "valid-after-bad"]
    assert [r.stream for r in page.records] == ["stdout", "stderr", "stderr", "unknown"]
    assert [r.pid for r in page.records] == [101, 101, 202, None]
    assert [r.host for r in page.records] == ["host-a", "host-a", "host-b", "host-b"]
    assert [r.rank for r in page.records] == [3, 3, 3, 3]
    assert page.records[0].timestamp == datetime.fromtimestamp(1_700_000_000.0, tz=UTC)
    assert page.records[2].timestamp is None
    assert page.next_cursor == "c5"


def test_log_cursor_roundtrip_and_duplicate_key_refusal() -> None:
    ctx = log_records.CursorContext(
        kind=log_records.CURSOR_KIND_WORKLOAD_LOG,
        mode=log_records.CURSOR_MODE_LIVE,
        attempt=4,
        workload="wl-1",
        topology="topo-1",
        ranks=(0, 1),
    )
    positions = (
        log_records.CursorPosition(0, "c0", cell="cell-a", local=0),
        log_records.CursorPosition(1, "c1", cell="cell-b", local=0),
    )
    encoded = log_records.encode_log_cursor(positions, context=ctx, bound=True)
    outcome = log_records.decode_log_cursor(encoded, expected=ctx)
    assert isinstance(outcome, log_records.CursorResume)
    assert outcome.bound is True
    assert outcome.attempt == 4
    assert outcome.cursors == {0: "c0", 1: "c1"}

    wrong_attempt = log_records.decode_log_cursor(encoded, expected=log_records.CursorContext(attempt=5, ranks=(0, 1)))
    assert isinstance(wrong_attempt, log_records.CursorIncompatible)
    assert wrong_attempt.reason == log_records.CURSOR_ATTEMPT_CHANGED

    import base64

    dup_raw = b'{"version":2,"version":2,"attempt":0,"cursors":[[0,"c0"]]}'
    dup_cursor = "eyvan-log-v2." + base64.urlsafe_b64encode(dup_raw).decode("ascii").rstrip("=")
    dup_out = log_records.decode_log_cursor(dup_cursor)
    assert isinstance(dup_out, log_records.CursorInvalid)
    assert dup_out.reason == log_records.CURSOR_DUPLICATE_KEY


def test_atomic_write_text_cleans_temp_files_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "state" / "record.json"
    _rc.atomic_write_text(target, '{"ok":true}')
    assert target.read_text(encoding="utf-8") == '{"ok":true}'

    def boom(_directory: Path) -> None:
        raise OSError("simulated fsync failure")

    target2 = tmp_path / "state" / "failed.json"
    with pytest.raises(OSError, match="simulated fsync failure"):
        _rc.atomic_write_text(target2, '{"fail":true}', unlink_published_on_error=True, fsync_dir_fn=boom)
    assert not target2.exists()
    leftovers = [p.name for p in (tmp_path / "state").iterdir() if p.name != "record.json"]
    assert leftovers == []


def test_http_retry_retries_transient_503_and_enforces_max_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class _FakeResp:
        def __init__(self, body: bytes, status: int = 200) -> None:
            self._body = body
            self.status = status
            self.closed = False

        def read(self, n: int = -1) -> bytes:
            return self._body if n < 0 else self._body[:n]

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: object) -> bool:
            self.closed = True
            return False

    def fake_urlopen(_req: object, timeout: float = 0.0, **_kw: object) -> _FakeResp:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError("https://192.0.2.1/item", 503, "busy", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        return _FakeResp(b"0123456789")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http_retry.time, "sleep", lambda _s: None)

    status, payload = http_retry.urlopen_retry("https://192.0.2.1/item", timeout=5.0, max_bytes=4)
    assert calls == 2
    assert status == 200
    assert payload == b"01234"


def test_native_gang_executor_bounds_and_clears_checkpoint_uri_cache() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/checkpoint"):
            body = json.loads(request.content)
            return httpx.Response(200, json={"remote_id": body["mutation"]["idempotency_key"]})
        return httpx.Response(200, json={"status": "ok", "runtime": "native-worker"})

    c1 = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://192.0.2.10:8100")
    c2 = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://192.0.2.11:8100")
    gang = NativeGangExecutor(
        [
            NativeGangMember("cell-a", ("http://192.0.2.10:8100",), "sec-a", MutationContext("k0", 1, "f1")),
            NativeGangMember("cell-b", ("http://192.0.2.11:8100",), "sec-b", MutationContext("k0", 1, "f2")),
        ],
        clients=[c1, c2],
    )
    for i in range(280):
        gang.checkpoint(
            f"wl-{i}",
            hook="echo ok",
            output_uri=f"gs://example-bucket/ckpt-{i}",
            context=MutationContext(f"ckpt-{i}", 1, "f-shared"),
        )
    assert len(gang._checkpoint_output_uris) == 256
    assert "wl-0" not in gang._checkpoint_output_uris
    assert "wl-279" in gang._checkpoint_output_uris
    gang.close()
    assert gang._checkpoint_output_uris == {}
    c1.close()
    c2.close()


def test_fencing_rejects_stale_generation_and_retires_predecessor(tmp_path: Path) -> None:
    fence_path = tmp_path / "wl.json"
    retired: list[tuple[str, int, str]] = []

    def load_fn(p: Path):
        return _rc.load_json_object(p, label="test")

    def write_fn(p: Path, doc):
        _rc.atomic_write_text(p, json.dumps(doc), fsync_dir=False, durable_cleanup=False)

    def retire_fn(rid: str, ctx: MutationContext) -> None:
        retired.append((rid, ctx.generation, ctx.fencing_token))

    _rc.claim_logical_workload_fence(
        fence_path,
        "wl-1",
        "r-1",
        MutationContext("k1", 1, "tok-1"),
        load_fn=load_fn,
        write_fn=write_fn,
        retire_fn=retire_fn,
    )
    with pytest.raises(StaleMutationError):
        _rc.claim_logical_workload_fence(
            fence_path,
            "wl-1",
            "r-0",
            MutationContext("k0", 0, "tok-0"),
            load_fn=load_fn,
            write_fn=write_fn,
            retire_fn=retire_fn,
        )
    with pytest.raises(StaleMutationError):
        _rc.claim_logical_workload_fence(
            fence_path,
            "wl-1",
            "r-1",
            MutationContext("k1", 1, "wrong"),
            load_fn=load_fn,
            write_fn=write_fn,
            retire_fn=retire_fn,
        )
    _rc.claim_logical_workload_fence(
        fence_path,
        "wl-1",
        "r-2",
        MutationContext("k2", 2, "tok-2"),
        load_fn=load_fn,
        write_fn=write_fn,
        retire_fn=retire_fn,
    )
    assert retired == [("r-1", 1, "tok-1")]


def test_track_client_and_index_scalar_media_parity_and_clean_close(tmp_path: Path) -> None:
    root = tmp_path / "tracking"
    scope = root / "org" / "project"
    spill = tmp_path / "spill"
    blob_payload = b"\x89PNG\r\n\x1a\n" + b"pixel-data" * 32
    run = track.start(
        "parity-run",
        project="project",
        uri=str(scope),
        spill_dir=spill,
        config={"lr": 1e-4, "arch": "demo"},
        flush_interval_s=30.0,
    )
    for step in range(500):
        run.log({"loss": 2.0 / (step + 1), "acc": step / 500.0}, step=step, axes={"tokens": step * 128})
    run.log({"nan_metric": float("nan")}, step=500)
    run.media("samples/img", blob_payload, content_type="image/png", caption="sample", step=10)
    run.media("samples/img_dup", blob_payload, content_type="image/png", caption="dup", step=11)
    run.finish()

    store = LocalTrackingStore(root)
    index = TrackingIndex(tmp_path / "index.sqlite3")
    try:
        scan_res = index.scan(store)
        assert scan_res.errors == 0
        assert scan_res.ingested_segments > 0
        runs = index.list_runs("org", "project")
        assert len(runs) == 1
        assert runs[0]["run_id"] == run.id

        detail = index.run_detail("org", "project", run.id)
        assert detail is not None
        assert detail["config"]["lr"] == pytest.approx(1e-4)

        series = index.series("org", "project", run.id, ["loss", "acc"], x="step", points=600)
        by_key = {entry["key"]: entry for entry in series["series"]}
        loss_pts = by_key["loss"]["points"]
        assert len(loss_pts) == 500
        assert loss_pts[0][1] == pytest.approx(2.0)
        assert loss_pts[-1][1] == pytest.approx(2.0 / 500.0)

        media_out = index.media("org", "project", run.id)
        items = media_out["media"]
        assert len(items) == 2
        assert items[0]["blob"]["sha256"] == items[1]["blob"]["sha256"]
    finally:
        index.close()
    # Second close must be idempotent and leave no open connection.
    index.close()
