# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Differential API parity, launcher discovery, and read-pool tests for Rust eyvan-tracker."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from eyvan.server.local import tracker as local_tracker
from eyvan.track._format import SegmentName, blob_key, encode_segment
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex, create_tracker_app

_BASE = "/api/v1/tracking"
_SCOPE = {"org_id": "org", "project_id": "project"}
_TOKEN = "synthetic-parity-token"
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}


def _find_rust_binary() -> Path:
    binary = local_tracker.discover_tracker_binary()
    if binary is None:
        pytest.fail(
            "eyvan-tracker Rust binary not found; build with "
            "`cargo build --release --manifest-path libs/eyvan/rust/Cargo.toml --bin eyvan-tracker`"
        )
    return binary


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _running_rust_tracker(
    store_uri: str,
    db_path: Path,
    *,
    token: str | None = _TOKEN,
    token_file: Path | None = None,
    scan_interval: float = 3600.0,
    use_env_token: bool = False,
) -> Any:
    binary = _find_rust_binary()
    port = _free_port()
    argv = [
        str(binary),
        "--store",
        store_uri,
        "--db",
        str(db_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--scan-interval",
        str(scan_interval),
    ]
    env = dict(os.environ)
    env.pop("EYVAN_TRACKER_TOKEN", None)
    if token_file is not None:
        argv.extend(["--token-file", str(token_file)])
    elif token is not None:
        if use_env_token:
            env["EYVAN_TRACKER_TOKEN"] = token
        else:
            argv.extend(["--token", token])

    proc = subprocess.Popen(
        argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 15.0
        ready = False
        with httpx.Client(timeout=2.0, trust_env=False, follow_redirects=False) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2.0)
                    raise RuntimeError(f"eyvan-tracker exited early ({proc.returncode}): {out}\n{err}")
                try:
                    resp = client.get(f"{base_url}{_BASE}/health")
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        ready = True
                        break
                except (httpx.HTTPError, ValueError):
                    pass
                time.sleep(0.02)
            if not ready:
                raise RuntimeError("eyvan-tracker failed to become healthy in time")
            yield base_url, client, proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def _assert_json_parity(py_val: Any, rs_val: Any, path: str = "$") -> None:
    if isinstance(py_val, bool) or isinstance(rs_val, bool):
        assert type(py_val) is type(rs_val) and py_val == rs_val, f"{path}: {py_val!r} != {rs_val!r}"
        return
    if py_val is None or rs_val is None:
        assert py_val is rs_val, f"{path}: {py_val!r} != {rs_val!r}"
        return
    if isinstance(py_val, int | float) and isinstance(rs_val, int | float):
        # Preserve exact equality for arbitrary-precision integers (e.g. 10**400).
        if isinstance(py_val, int) and isinstance(rs_val, int):
            assert py_val == rs_val, f"{path}: int {py_val!r} != {rs_val!r}"
            return
        assert math.isclose(float(py_val), float(rs_val), rel_tol=1e-12, abs_tol=1e-15), (
            f"{path}: float {py_val!r} != {rs_val!r}"
        )
        return
    if isinstance(py_val, str) and isinstance(rs_val, str):
        assert py_val == rs_val, f"{path}: str {py_val!r} != {rs_val!r}"
        return
    if isinstance(py_val, list) and isinstance(rs_val, list):
        assert len(py_val) == len(rs_val), f"{path}: list len {len(py_val)} != {len(rs_val)}"
        for idx, (a, b) in enumerate(zip(py_val, rs_val, strict=True)):
            _assert_json_parity(a, b, f"{path}[{idx}]")
        return
    if isinstance(py_val, dict) and isinstance(rs_val, dict):
        assert set(py_val) == set(rs_val), f"{path}: keys {sorted(py_val)} != {sorted(rs_val)}"
        for key in py_val:
            _assert_json_parity(py_val[key], rs_val[key], f"{path}.{key}")
        return
    raise AssertionError(
        f"{path}: type mismatch {type(py_val).__name__}({py_val!r}) != {type(rs_val).__name__}({rs_val!r})"
    )


def _put(
    store: LocalTrackingStore,
    stream: str,
    records: list[dict[str, Any]],
    *,
    run: str = "run-main",
    attempt: int = 1,
    rank: int = 0,
    seq: int = 0,
    writer: str = "bbbbbbbbbbbb",
) -> str:
    name = SegmentName(attempt, rank, writer, seq).filename
    key = f"org/project/{run}/{stream}/{name}"
    store.put(key, encode_segment(records))
    return key


def _seed_comprehensive_corpus(store: LocalTrackingStore) -> dict[str, Any]:
    blob_bytes = b"\x89PNG-synthetic-payload-bytes"
    digest = hashlib.sha256(blob_bytes).hexdigest()
    ref = {"sha256": digest, "content_type": "image/png", "bytes": len(blob_bytes)}
    store.put(f"org/project/{blob_key('run-main', digest)}", blob_bytes)

    missing_digest = hashlib.sha256(b"missing-blob-bytes").hexdigest()
    missing_ref = {"sha256": missing_digest, "content_type": "image/jpeg", "bytes": 18}

    other_digest = hashlib.sha256(b"other-run-blob").hexdigest()
    other_ref = {"sha256": other_digest, "content_type": "image/png", "bytes": 14}
    store.put(f"org/project/{blob_key('run-other', other_digest)}", b"other-run-blob")
    store.put(f"org/project/{blob_key('run-main', other_digest)}", b"other-run-blob")

    # Meta: immutable earliest owner/visibility + rogue attempt + config/summary/stats/finish
    _put(
        store,
        "meta",
        [
            {
                "op": "start",
                "t": 100.0,
                "name": "initial",
                "group": "grp-a",
                "tags": ["rl", "v1"],
                "workload_id": "wl/42",
                "owner": "alice smith",
                "visibility": "private",
                "experiment": "exp-alpha",
            },
            {"op": "config", "t": 101.0, "config": {"lr": 1e-4, "pad": "x" * 1500}},
            {"op": "summary", "t": 102.0, "summary": {"a": 1, "b": 2}},
            {"op": "finish", "t": 105.0, "status": "failed"},
        ],
        attempt=1,
        seq=0,
    )
    _put(
        store,
        "meta",
        [
            {
                "op": "start",
                "t": 200.0,
                "name": "resumed-ppo",
                "owner": "mallory",
                "visibility": "team",
                "tags": ["rl", "v2"],
            },
            {"op": "config", "t": 201.0, "config": {"lr": 2e-4, "pad": "y" * 1500}},
            {
                "op": "stats",
                "t": 202.0,
                "records": 10,
                "dropped": {"keys": 1, "rate": 2, "invalid": 0, "queue": 3},
                "spilled": 1,
            },
        ],
        attempt=2,
        seq=0,
    )
    _put(
        store,
        "meta",
        [
            {"op": "finish", "t": 210.0, "status": "failed"},
            {
                "op": "stats",
                "t": 203.0,
                "records": 15,
                "dropped": {"keys": 1, "rate": 2, "invalid": 1, "queue": 3},
                "spilled": 2,
            },
        ],
        attempt=2,
        seq=1,
    )
    _put(
        store,
        "meta",
        [{"op": "finish", "t": 210.0, "status": "finished", "summary": {"a": 9}}],
        attempt=2,
        seq=2,
    )
    _put(
        store,
        "meta",
        [
            {
                "op": "stats",
                "t": 204.0,
                "records": 5,
                "dropped": {"keys": 0, "rate": 1, "invalid": 0, "queue": 0},
                "spilled": 0,
            }
        ],
        attempt=2,
        writer="aaaaaaaaaaaa",
        seq=0,
    )

    # Scalars: >260 metrics (priority cap test), multi-attempt replay, nonfinite, custom axis, float extremes
    many: dict[str, Any] = {f"grad_norm/parameters/layer.{i:03d}": 0.01 * (i + 1) for i in range(270)}
    many["train/loss"] = 1.5
    many["eval/loss"] = 1.75
    many["nan_only"] = "nan"
    _put(
        store,
        "scalars",
        [
            {"step": 0, "t": 110.0, "v": many, "x": {"frames": 0}},
            {"step": 1, "t": 111.0, "v": {"train/loss": "nan"}, "x": {"frames": 10}},
            {"step": 2, "t": 112.0, "v": {"train/loss": 0.9}, "x": {}},
            {"step": 3, "t": 113.0, "v": {"train/loss": "inf"}, "x": {"frames": 30}},
            {"step": 4, "t": 114.0, "v": {"train/loss": 0.5}, "x": {"frames": 40}},
            {"step": 5, "t": 115.0, "v": {"train/loss": "-inf"}, "x": {"frames": 50}},
        ],
        attempt=1,
        rank=0,
    )
    _put(
        store,
        "scalars",
        [
            {"step": 1, "t": 211.0, "v": {"train/loss": 1.1}, "x": {"frames": 11}},
            {"step": 6, "t": 216.0, "v": {"train/loss": 0.25}, "x": {"frames": 60}},
        ],
        attempt=2,
        rank=0,
    )
    _put(
        store,
        "scalars",
        [{"step": 6, "t": 217.0, "v": {"train/loss": 9.99}, "x": {}}],
        attempt=2,
        rank=2,
    )
    # Extreme float cancellation residual + float max
    _put(
        store,
        "scalars",
        [
            {"step": 0, "t": 120.0, "v": {"extreme": sys.float_info.max, "allmax": sys.float_info.max}, "x": {}},
            {"step": 1, "t": 121.0, "v": {"extreme": -sys.float_info.max, "allmax": sys.float_info.max}, "x": {}},
            {"step": 2, "t": 122.0, "v": {"extreme": 3e-100, "allmax": sys.float_info.max}, "x": {}},
        ],
        attempt=1,
        seq=1,
    )

    # Histograms
    def hist_rec(step: int, **kw: Any) -> dict[str, Any]:
        return {
            "key": "advantages",
            "step": step,
            "t": 130.0 + step,
            "edges": [0.0, 1.0, 2.0],
            "counts": [2, 4],
            "n": 6,
            "under": 1,
            "over": 0,
            "nonfinite": 0,
            "min": 0.0,
            "max": 2.0,
            "mean": 1.0,
            "std": 0.5,
            "x": {"frames": step * 10},
            **kw,
        }

    _put(store, "hist", [hist_rec(0), hist_rec(1), hist_rec(2)], attempt=1, rank=0)
    _put(
        store,
        "hist",
        [hist_rec(1, edges=[-2.0, 0.0, 2.0], counts=[4, 8], n=12, t=231.0)],
        attempt=2,
        rank=0,
    )

    # Episodes (train + eval + natural sort + lags + big ints + nonfinite + replay frontier)
    def ep_rec(step: int | None, ret: Any, **kw: Any) -> dict[str, Any]:
        return {
            "t": 140.0 + (step or 0),
            "step": step,
            "ret": ret,
            "length": 10,
            "success": True,
            "kind": "train",
            "actor": "actor 2",
            "env": "Pong",
            "seed": 7,
            "policy_version": 2,
            "learner_version": 4,
            "checkpoint": None,
            "x": {"frames": (step or 0) * 10},
            "extra": {"bonus": 1.5},
            **kw,
        }

    _put(
        store,
        "episodes",
        [
            ep_rec(1, 5.0, t=140.0, actor="actor 2", env="A", success=True, policy_version=2, learner_version=2),
            ep_rec(2, 15.0, t=141.0, actor="actor 10", env="B", success=False, policy_version=2, learner_version=19),
            ep_rec(5, 99.0, t=142.0, actor="actor 2", env="A", success=None, policy_version=3, learner_version=2),
            ep_rec(None, "nan", t=143.0, actor=None, env=None, success=None, length=10**400),
            ep_rec(3, 8.0, t=144.0, kind="eval", checkpoint="ckpt-1", policy_version=1),
            ep_rec(4, 12.0, t=145.0, kind="eval", checkpoint="ckpt-1", policy_version=2),
        ],
        attempt=1,
    )
    _put(
        store,
        "episodes",
        [
            ep_rec(5, 25.0, t=245.0, actor="actor 2", env="A", success=True, policy_version=2, learner_version=17),
            ep_rec(6, 10.0, t=246.0, kind="eval", checkpoint=None, policy_version=3),
            ep_rec(7, 10.0, t=247.0, kind="eval", checkpoint=None, policy_version=3),
            ep_rec(8, "inf", t=248.0, kind="eval", checkpoint=None, policy_version=None),
        ],
        attempt=2,
    )

    # Rollouts
    _put(
        store,
        "rollouts",
        [
            {
                "t": 150.0,
                "step": 2,
                "episode_id": "ep-old",
                "actor": "actor 2",
                "env": "Pong",
                "kind": "train",
                "policy_version": 1,
                "length": 2,
                "tracks": {"reward": [1.0, 2.0], "value": [None, "nan"]},
                "actions": [0, 1],
                "action_names": ["left", "right"],
                "ret": 3.0,
                "video": ref,
                "fps": 24.0,
                "x": {},
            },
            {
                "t": 151.0,
                "step": 6,
                "episode_id": "ep-replayed",
                "actor": "actor 2",
                "env": "Pong",
                "kind": "eval",
                "policy_version": 1,
                "length": 2,
                "tracks": {"reward": [0.0, 1.0]},
                "actions": None,
                "action_names": None,
                "ret": None,
                "video": None,
                "fps": None,
                "x": {},
            },
        ],
        attempt=1,
    )

    # Completions (multiple prompt formats, big int tokens, extreme rewards, sort modes)
    qwen_prompt = (
        'system\nReasoning effort high.\n<tools>\n{"name":"py"}\n</tools>\n'
        "user\nProve p^2 - 1 is divisible by 24.\nassistant\n<think>\n"
    )
    openai_prompt = json.dumps(
        [
            {"role": "system", "content": "Helper"},
            {"role": "user", "content": "Fix race in Queue.pop()."},
        ]
    )
    chatml_prompt = "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nSolve x^2=4<|im_end|>\n<|im_start|>assistant\n"
    _put(
        store,
        "completions",
        [
            {
                "t": 250.0,
                "step": 5,
                "group": "g-qwen",
                "prompt": qwen_prompt + (" " * 320),
                "answer": "proof",
                "policy_version": 2,
                "responses": [
                    {
                        "text": "r1",
                        "rewards": {"correct": 2.0, "format": 1.0},
                        "reward": 2.0,
                        "advantage": 0.0,
                        "tokens": 12,
                        "kl": 0.05,
                        "truncated": False,
                    },
                    {
                        "text": "r2",
                        "rewards": {"correct": 2.0, "format": 1.0},
                        "reward": 2.0,
                        "advantage": 0.0,
                        "tokens": 18,
                        "kl": None,
                        "truncated": True,
                    },
                ],
            },
            {
                "t": 251.0,
                "step": 6,
                "group": "g-openai",
                "prompt": openai_prompt,
                "answer": None,
                "policy_version": 3,
                "responses": [
                    {
                        "text": "ok",
                        "rewards": {"correct": "nan", "format": 1.0},
                        "reward": "nan",
                        "advantage": "inf",
                        "tokens": 10**400,
                        "kl": 0.01,
                        "truncated": None,
                    }
                ],
            },
            {
                "t": 252.0,
                "step": 7,
                "group": "g-chatml",
                "prompt": chatml_prompt,
                "answer": "2",
                "policy_version": 4,
                "responses": [
                    {
                        "text": "a",
                        "rewards": {"correct": 1e308},
                        "reward": 1e308,
                        "advantage": 1.0,
                        "tokens": 10,
                        "kl": 0.0,
                        "truncated": False,
                    },
                    {
                        "text": "b",
                        "rewards": {"correct": -1e308},
                        "reward": -1e308,
                        "advantage": -1.0,
                        "tokens": 20,
                        "kl": 0.0,
                        "truncated": False,
                    },
                ],
            },
        ],
        attempt=2,
    )

    # Tables (including exact big ints + blob ref)
    _put(
        store,
        "tables",
        [
            {
                "t": 260.0,
                "step": 5,
                "key": "eval/cases",
                "columns": ["id", "big", "img", "flag"],
                "rows": [
                    [2**60 + 1, 10**400, ref, True],
                    [2, -(10**400), missing_ref, None],
                ],
            },
            {
                "t": 261.0,
                "step": 6,
                "key": "eval/cases",
                "columns": ["id", "big", "img", "flag"],
                "rows": [[3, 42, ref, False]],
            },
        ],
        attempt=2,
    )

    # Media
    _put(
        store,
        "media",
        [
            {"t": 270.0, "step": 5, "key": "frames/rgb", "caption": "present", "blob": ref},
            {"t": 271.0, "step": 6, "key": "frames/rgb", "caption": "missing", "blob": missing_ref},
        ],
        attempt=2,
    )

    # Corrupt segments (must be isolated atomically without poisoning valid data)
    store.put(
        f"org/project/run-main/scalars/{SegmentName(1, 0, 'cccccccccccc', 0).filename}",
        b"not gzip at all",
    )
    store.put(
        f"org/project/run-main/media/{SegmentName(2, 0, 'cccccccccccc', 1).filename}",
        encode_segment(
            [
                {
                    "t": 280.0,
                    "step": 7,
                    "key": "bad",
                    "caption": None,
                    "blob": {"sha256": digest, "content_type": "text/html", "bytes": 10},
                }
            ]
        ),
    )
    surrogate_seg = json.dumps({"t": 1, "op": "config", "config": {"bad": chr(0xD800)}}, ensure_ascii=True) + "\n"
    store.put(
        f"org/project/run-main/meta/{SegmentName(2, 0, 'cccccccccccc', 2).filename}",
        gzip.compress(surrogate_seg.encode("ascii")),
    )

    # Second run to test list_runs sorting & cross-run blob isolation
    _put(
        store,
        "media",
        [{"t": 50.0, "step": 1, "key": "m", "caption": None, "blob": other_ref}],
        run="run-other",
    )
    # A sparse benchmark must survive even when higher-priority scores alone exceed the cap.
    score_keys = ("score", "avg_at_k", "pass_rate", "pass_at_k", "acc_norm")
    evaluation = {
        f"eval/task{i:02}/{key}": i / 64
        for i in range(63)
        for key in (*score_keys, "agg_tok_per_s", "duration_s", "samples", "tokens")
    }
    evaluation["eval/task63/exact_match"] = 0.75
    _put(store, "scalars", [{"step": 1, "t": 100.0, "v": evaluation}], run="run-other")
    _put(store, "meta", [{"op": "start", "t": 300.0, "workload_id": ""}], run="run-empty")
    return {
        "digest": digest,
        "blob_bytes": blob_bytes,
        "missing_digest": missing_digest,
        "other_digest": other_digest,
    }


def test_differential_parity_across_all_endpoints(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    meta = _seed_comprehensive_corpus(store)
    py_index = TrackingIndex(tmp_path / "py.sqlite3")
    rs_db = tmp_path / "rs.sqlite3"

    with (
        TestClient(create_tracker_app(store, py_index, token=_TOKEN, scan_interval_s=3600)) as py_client,
        _running_rust_tracker(store.root, rs_db, token=_TOKEN) as (rs_url, rs_client, _proc),
    ):
        try:
            # 1. Health (unauthenticated)
            py_h = py_client.get(f"{_BASE}/health")
            rs_h = rs_client.get(f"{rs_url}{_BASE}/health")
            assert py_h.status_code == rs_h.status_code == 200
            py_hj, rs_hj = py_h.json(), rs_h.json()
            assert py_hj["status"] == rs_hj["status"] == "ok"
            assert py_hj["service"] == rs_hj["service"] == "eyvan-tracker"
            assert py_hj["store"] == rs_hj["store"] == store.root
            assert py_hj["indexed_segments"] == rs_hj["indexed_segments"]
            assert isinstance(rs_hj["last_scan_at"], float)

            # All JSON endpoints + query variants
            cases: list[tuple[str, list[tuple[str, str]]]] = [
                ("runs", [("org_id", "org"), ("project_id", "project")]),
                ("runs", [("org_id", "org"), ("project_id", "project"), ("status", "finished")]),
                ("runs", [("org_id", "org"), ("project_id", "project"), ("limit", "1")]),
                # run-main belongs to wl/42, not to the workload named after its run ID.
                ("runs", [*_SCOPE.items(), ("workload_id", "wl/42"), ("limit", "1")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "run-main")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "run-other"), ("limit", "1")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "run-empty")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "wl/42"), ("status", "running")]),
                ("runs", [("org_id", "other"), ("project_id", "project"), ("workload_id", "wl/42")]),
                ("runs", [("org_id", "org"), ("project_id", "other"), ("workload_id", "wl/42")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "x")]),
                ("runs", [*_SCOPE.items(), ("workload_id", "é" * 128)]),
                ("runs/run-main", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-other", [("org_id", "org"), ("project_id", "project")]),
                ("runs/missing", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/samples", [*_SCOPE.items(), ("key", "train/loss")]),
                ("runs/run-main/samples", [*_SCOPE.items(), ("key", "train/loss"), ("limit", "3"), ("offset", "2")]),
                ("runs/run-main/samples", [*_SCOPE.items(), ("key", "absent")]),
                ("runs/missing/samples", [*_SCOPE.items(), ("key", "train/loss")]),
                (
                    "runs/run-main/series",
                    [("org_id", "org"), ("project_id", "project"), ("key", "train/loss"), ("key", "eval/loss")],
                ),
                (
                    "runs/run-main/series",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("key", "train/loss"),
                        ("include_replayed", "true"),
                        ("points", "3"),
                    ],
                ),
                (
                    "runs/run-main/series",
                    [("org_id", "org"), ("project_id", "project"), ("key", "train/loss"), ("x", "frames")],
                ),
                (
                    "runs/run-main/series",
                    [("org_id", "org"), ("project_id", "project"), ("key", "train/loss"), ("x", "time"), ("rank", "2")],
                ),
                (
                    "runs/run-main/series",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("key", "extreme"),
                        ("key", "allmax"),
                        ("points", "1"),
                    ],
                ),
                (
                    "runs/run-main/histograms",
                    [("org_id", "org"), ("project_id", "project"), ("key", "advantages"), ("bins", "4")],
                ),
                (
                    "runs/run-main/histograms",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("key", "advantages"),
                        ("x", "frames"),
                        ("points", "2"),
                        ("bins", "7"),
                    ],
                ),
                (
                    "runs/run-main/histograms",
                    [("org_id", "org"), ("project_id", "project"), ("key", "absent")],
                ),
                ("runs/run-main/episodes", [("org_id", "org"), ("project_id", "project")]),
                (
                    "runs/run-main/episodes",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("include_replayed", "true"),
                        ("limit", "2"),
                        ("offset", "1"),
                    ],
                ),
                (
                    "runs/run-main/episodes",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("kind", "train"),
                        ("actor", "actor 2"),
                        ("env", "A"),
                    ],
                ),
                (
                    "runs/run-main/episodes",
                    [("org_id", "org"), ("project_id", "project"), ("offset", str(10**100))],
                ),
                ("runs/run-main/episodes/curve", [("org_id", "org"), ("project_id", "project"), ("points", "2")]),
                (
                    "runs/run-main/episodes/curve",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("metric", "length"),
                        ("x", "frames"),
                        ("points", "2"),
                    ],
                ),
                ("runs/run-main/episodes/breakdown", [("org_id", "org"), ("project_id", "project"), ("last", "2")]),
                ("runs/run-main/episodes/breakdown", [("org_id", "org"), ("project_id", "project"), ("kind", "eval")]),
                ("runs/run-main/rollouts", [("org_id", "org"), ("project_id", "project")]),
                (
                    "runs/run-main/rollouts",
                    [("org_id", "org"), ("project_id", "project"), ("include_replayed", "true")],
                ),
                ("runs/run-main/rollouts/a1-r0-bbbbbbbbbbbb-0-0", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/rollouts/a1-r0-bbbbbbbbbbbb-0-1", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/rollouts/a1-r0-bbbbbbbbbbbb-0-99", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/completions", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/completions", [("org_id", "org"), ("project_id", "project"), ("sort", "zero_variance")]),
                ("runs/run-main/completions", [("org_id", "org"), ("project_id", "project"), ("sort", "reward")]),
                ("runs/run-main/completions", [("org_id", "org"), ("project_id", "project"), ("step", "5")]),
                ("runs/run-main/completions/stats", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/completions/stats", [("org_id", "org"), ("project_id", "project"), ("points", "1")]),
                ("runs/run-main/completions/a2-r0-bbbbbbbbbbbb-0-0", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/completions/a2-r0-bbbbbbbbbbbb-0-99", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/tables", [("org_id", "org"), ("project_id", "project")]),
                ("runs/run-main/tables", [("org_id", "org"), ("project_id", "project"), ("key", "eval/cases")]),
                (
                    "runs/run-main/tables",
                    [("org_id", "org"), ("project_id", "project"), ("key", "eval/cases"), ("step", "5")],
                ),
                ("runs/run-main/tables", [("org_id", "org"), ("project_id", "project"), ("key", "absent")]),
                ("runs/run-main/media", [("org_id", "org"), ("project_id", "project")]),
                (
                    "runs/run-main/media",
                    [
                        ("org_id", "org"),
                        ("project_id", "project"),
                        ("key", "frames/rgb"),
                        ("limit", "1"),
                        ("offset", "1"),
                    ],
                ),
            ]

            for route, params in cases:
                py_r = py_client.get(f"{_BASE}/{route}", params=params, headers=_AUTH)
                rs_r = rs_client.get(f"{rs_url}{_BASE}/{route}", params=params, headers=_AUTH)
                assert py_r.status_code == rs_r.status_code, (
                    f"{route} {params}: status py={py_r.status_code} rs={rs_r.status_code} body={rs_r.text}"
                )
                _assert_json_parity(py_r.json(), rs_r.json(), path=f"{route}{params}")
                if py_r.status_code == 200 and route.startswith("runs/"):
                    for hdr in ("x-eyvan-run-visibility", "x-eyvan-run-owner", "x-eyvan-workload-id"):
                        assert py_r.headers.get(hdr) == rs_r.headers.get(hdr), (
                            f"{route}: header {hdr} py={py_r.headers.get(hdr)!r} rs={rs_r.headers.get(hdr)!r}"
                        )

            # Blob endpoint: 200 bytes + security headers + X-Eyvan-* headers, 404 missing/other-run, 500 tampered
            blob_route = f"{_BASE}/runs/run-main/blobs/{meta['digest']}"
            py_b = py_client.get(blob_route, params=_SCOPE, headers=_AUTH)
            rs_b = rs_client.get(f"{rs_url}{blob_route}", params=_SCOPE, headers=_AUTH)
            assert py_b.status_code == rs_b.status_code == 200
            assert py_b.content == rs_b.content == meta["blob_bytes"]
            for hdr in (
                "content-type",
                "x-content-type-options",
                "content-security-policy",
                "cache-control",
                "content-disposition",
                "x-eyvan-run-visibility",
                "x-eyvan-run-owner",
                "x-eyvan-workload-id",
            ):
                assert py_b.headers.get(hdr) == rs_b.headers.get(hdr), f"blob header {hdr}"

            for bad_digest in (meta["missing_digest"], meta["other_digest"]):
                p404 = py_client.get(f"{_BASE}/runs/run-main/blobs/{bad_digest}", params=_SCOPE, headers=_AUTH)
                r404 = rs_client.get(f"{rs_url}{_BASE}/runs/run-main/blobs/{bad_digest}", params=_SCOPE, headers=_AUTH)
                assert p404.status_code == r404.status_code == 404
                assert p404.json() == r404.json()

            # Tampered blob bytes -> 500 without leaking bytes
            blob_file = store.directory / f"org/project/{blob_key('run-main', meta['digest'])}"
            blob_file.write_bytes(b"tampered-secret-bytes")
            p500 = py_client.get(blob_route, params=_SCOPE, headers=_AUTH)
            r500 = rs_client.get(f"{rs_url}{blob_route}", params=_SCOPE, headers=_AUTH)
            assert p500.status_code == r500.status_code == 500
            assert p500.json() == r500.json() == {"detail": "blob integrity check failed"}
            assert b"tampered-secret-bytes" not in r500.content
        finally:
            py_index.close()


def test_auth_error_redaction_and_invalid_queries_parity(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    _put(store, "scalars", [{"step": 1, "t": 100.0, "v": {"loss": 0.5}}], run="run")
    py_index = TrackingIndex(tmp_path / "py.sqlite3")
    rs_db = tmp_path / "rs.sqlite3"

    with (
        TestClient(create_tracker_app(store, py_index, token=_TOKEN, scan_interval_s=3600)) as py_client,
        _running_rust_tracker(store.root, rs_db, token=_TOKEN) as (rs_url, rs_client, _proc),
    ):
        try:
            # Auth checks
            for hdrs in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic abc"}):
                p = py_client.get(f"{_BASE}/runs", params=_SCOPE, headers=hdrs)
                r = rs_client.get(f"{rs_url}{_BASE}/runs", params=_SCOPE, headers=hdrs)
                assert p.status_code == r.status_code == 401
                assert r.headers["www-authenticate"] == "Bearer"
                assert _TOKEN not in r.text
            # Case-insensitive Bearer scheme
            ok = rs_client.get(f"{rs_url}{_BASE}/runs", params=_SCOPE, headers={"Authorization": f"bEaReR {_TOKEN}"})
            assert ok.status_code == 200

            # Invalid parameters return JSON 400 matching Python
            invalid_cases: list[tuple[str, dict[str, Any]]] = [
                ("runs", {"org_id": "../escape", "project_id": "project"}),
                ("runs", {"org_id": "org", "project_id": "project", "limit": "0"}),
                ("runs", {**_SCOPE, "workload_id": ""}),
                ("runs", {**_SCOPE, "workload_id": "x" * 129}),
                ("runs/bad%20id", _SCOPE),
                ("runs/run/series", {**_SCOPE, "key": "loss", "points": "0"}),
                ("runs/run/series", {**_SCOPE, "key": "loss", "points": "5001"}),
                ("runs/run/samples", _SCOPE),
                ("runs/run/samples", {**_SCOPE, "key": "loss", "limit": "+1"}),
                ("runs/run/samples", {**_SCOPE, "key": "loss", "limit": "101"}),
                ("runs/run/samples", {**_SCOPE, "key": "loss", "offset": str(2**53)}),
                ("runs/run/samples", {**_SCOPE, "key": ["loss", "loss"]}),
                ("runs/run/histograms", _SCOPE),
                ("runs/run/histograms", {**_SCOPE, "key": "k", "bins": "257"}),
                ("runs/run/episodes", {**_SCOPE, "kind": "invalid"}),
                ("runs/run/episodes", {**_SCOPE, "include_replayed": "notabool"}),
                ("runs/run/episodes", {**_SCOPE, "offset": "-1"}),
                ("runs/run/episodes/curve", {**_SCOPE, "metric": "bad"}),
                ("runs/run/episodes/breakdown", {**_SCOPE, "last": "5001"}),
                ("runs/run/rollouts/bad", _SCOPE),
                ("runs/run/completions", {**_SCOPE, "sort": "bad"}),
                ("runs/run/completions/bad", _SCOPE),
                ("runs/run/completions/stats", {**_SCOPE, "points": "0"}),
                ("runs/run/tables", {**_SCOPE, "key": "bad key"}),
                ("runs/run/media", {**_SCOPE, "limit": "1001"}),
                ("runs/run/blobs/not-a-digest", _SCOPE),
            ]
            for route, params in invalid_cases:
                p = py_client.get(f"{_BASE}/{route}", params=params, headers=_AUTH)
                r = rs_client.get(f"{rs_url}{_BASE}/{route}", params=params, headers=_AUTH)
                assert p.status_code == r.status_code == 400, f"{route} {params}: py={p.status_code} rs={r.status_code}"
                assert isinstance(r.json().get("detail"), str)
        finally:
            py_index.close()


def test_gzip_background_scan_token_file_and_sqlite_interop(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    _put(
        store,
        "meta",
        [
            {"op": "start", "t": time.time(), "name": "live-run"},
            {"op": "config", "t": time.time(), "config": {"p": "z" * 2048}},
        ],
        run="live",
    )
    _put(store, "scalars", [{"step": 1, "t": time.time(), "v": {"loss": 1.0}}], run="live", seq=0)

    token_file = tmp_path / "token"
    token_file.write_text(_TOKEN + "\n", encoding="utf-8")
    token_file.chmod(0o600)
    rs_db = tmp_path / "interop.sqlite3"

    with _running_rust_tracker(store.root, rs_db, token_file=token_file, scan_interval=0.05) as (rs_url, client, _proc):
        # Gzip compression verified on raw headers
        raw_resp = client.get(
            f"{rs_url}{_BASE}/runs/live",
            params=_SCOPE,
            headers={**_AUTH, "Accept-Encoding": "gzip"},
        )
        assert raw_resp.status_code == 200
        assert raw_resp.headers.get("content-encoding") == "gzip"
        assert raw_resp.json()["last_step"] == 1

        # Background scan ingests new segment live
        _put(store, "scalars", [{"step": 2, "t": time.time(), "v": {"loss": 0.5}}], run="live", seq=1)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            detail = client.get(f"{rs_url}{_BASE}/runs/live", params=_SCOPE, headers=_AUTH).json()
            if detail["last_step"] == 2:
                break
            time.sleep(0.05)
        else:
            pytest.fail("Rust eyvan-tracker background scan did not ingest new segment")

    # SQLite interoperability (Rust -> Python): Python TrackingIndex opens Rust-built DB cleanly
    py_index = TrackingIndex(rs_db)
    try:
        detail = py_index.run_detail("org", "project", "live")
        assert detail is not None
        assert detail["name"] == "live-run"
        assert detail["last_step"] == 2
        assert py_index.series("org", "project", "live", ["loss"])["series"][0]["total"] == 2
    finally:
        py_index.close()

    # SQLite interoperability (Python -> Rust): Rust opens Python-built DB and backfills stats/axes
    py_only_store = LocalTrackingStore(tmp_path / "py_only_store")
    _put(
        py_only_store,
        "scalars",
        [{"step": 1, "t": 100.0, "v": {"loss": 0.75}, "x": {"tokens": 512}}],
        run="from-py",
    )
    py_db = tmp_path / "from_py.sqlite3"
    py_builder = TrackingIndex(py_db)
    try:
        py_builder.scan(py_only_store)
    finally:
        py_builder.close()
    with _running_rust_tracker(py_only_store.root, py_db, token=_TOKEN) as (url2, client2, _p2):
        r_detail = client2.get(f"{url2}{_BASE}/runs/from-py", params=_SCOPE, headers=_AUTH)
        assert r_detail.status_code == 200
        assert r_detail.json()["axes"] == ["tokens"]
        assert r_detail.json()["last_step"] == 1
        r_ser = client2.get(
            f"{url2}{_BASE}/runs/from-py/series",
            params={**_SCOPE, "key": "loss", "x": "tokens"},
            headers=_AUTH,
        )
        assert r_ser.status_code == 200
        assert r_ser.json()["series"][0]["points"] == [[512.0, 0.75, 0.75, 0.75]]


def test_cli_flags_and_scan_once(tmp_path: Path) -> None:
    binary = _find_rust_binary()
    help_res = subprocess.run([str(binary), "--help"], capture_output=True, text=True, check=False)
    assert help_res.returncode == 0
    for flag in ("--store", "--db", "--host", "--port", "--token", "--token-file", "--scan-interval", "--log-level"):
        assert flag in help_res.stdout

    missing = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert missing.returncode == 2
    assert "--store" in missing.stderr

    store = LocalTrackingStore(tmp_path / "store")
    _put(store, "scalars", [{"step": 1, "t": 100.0, "v": {"loss": 0.4}}], run="r1")
    scan_res = subprocess.run(
        [str(binary), "--store", store.root, "--db", str(tmp_path / "scan.sqlite3"), "--scan-once"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert scan_res.returncode == 0, scan_res.stderr
    summary = json.loads(scan_res.stdout)
    assert summary["ingested_segments"] == 1
    assert summary["indexed_segments"] == 1
    assert summary["errors"] == 0


def test_local_tracker_auto_discovery_live_launch_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binary = _find_rust_binary()
    assert local_tracker.discover_tracker_binary() == binary

    # Verify `#!` Python wrapper scripts are NEVER treated as native binaries, even when
    # a wrapper precedes a real native binary on PATH (common in activated venvs / Docker).
    venv_bin = tmp_path / "venv_bin"
    native_bin = tmp_path / "native_bin"
    venv_bin.mkdir()
    native_bin.mkdir()
    fake_script = venv_bin / "eyvan-tracker"
    fake_script.write_text("#!/usr/bin/env python3\nprint('wrapper')\n", encoding="utf-8")
    fake_script.chmod(0o755)
    copied_native = native_bin / "eyvan-tracker"
    copied_native.symlink_to(binary)
    assert local_tracker._is_native_binary(fake_script) is False
    assert local_tracker._is_native_binary(binary) is True
    # Exercise multi-entry PATH scan with wrapper shadowing native binary (workspace candidates disabled).
    with monkeypatch.context() as mp:
        mp.setattr(local_tracker, "__file__", str(tmp_path / "a" / "b" / "c" / "d" / "tracker.py"))
        mp.setattr(local_tracker.os, "get_exec_path", lambda: [str(venv_bin), str(native_bin)])
        assert local_tracker.discover_tracker_binary() == binary.resolve()

    # Real end-to-end launch using LocalTrackerSupervisor auto-discovering the Rust binary!
    store_dir = tmp_path / "store"
    store = LocalTrackingStore(store_dir)
    _put(store, "meta", [{"op": "start", "t": time.time(), "name": "supervised"}], run="sup-run")
    port = _free_port()
    supervisor = local_tracker.LocalTrackerSupervisor(directory=tmp_path / "tracker")
    record = supervisor.up(store_uri=str(store_dir), port=port, timeout_s=10.0)
    try:
        assert stat.S_IMODE(supervisor.directory.stat().st_mode) == 0o700
        assert stat.S_IMODE((supervisor.directory / "record.json").stat().st_mode) == 0o600
        assert stat.S_IMODE((supervisor.directory / "token").stat().st_mode) == 0o600
        assert set(json.loads((supervisor.directory / "record.json").read_text())) == {
            "url",
            "pid",
            "store",
            "db",
            "log",
            "token_path",
        }
        assert supervisor.status()["status"] == "running"
        token = local_tracker.read_tracker_token(record)
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            runs_resp = client.get(
                f"{record.url}{_BASE}/runs",
                params=_SCOPE,
                headers={"Authorization": f"Bearer {token}"},
            )
            assert runs_resp.status_code == 200
            assert runs_resp.json()["runs"][0]["run_id"] == "sup-run"
    finally:
        supervisor.down()
    assert supervisor.status()["status"] == "stopped"
    assert not local_tracker.daemon.process_is_alive(record.pid)

    # Transparent fallback to Python when native binary is absent.
    monkeypatch.setattr(local_tracker, "discover_tracker_binary", lambda: None)
    launched_argv: list[tuple[str, ...]] = []
    live: set[int] = set()
    args_map: dict[int, tuple[str, ...]] = {}

    def fake_launch(argv: tuple[str, ...], environment: dict[str, str], log: Path) -> int:
        launched_argv.append(argv)
        live.add(42424)
        args_map[42424] = argv
        return 42424

    fallback_sup = local_tracker.LocalTrackerSupervisor(
        directory=tmp_path / "fallback-tracker",
        launcher=fake_launch,
        health_probe=lambda _url: bool(live),
        process_liveness=lambda pid: pid in live,
        argument_reader=args_map.get,
        process_terminator=lambda pid: live.discard(pid),
        process_killer=lambda pid: live.discard(pid),
    )
    fallback_sup.up(store_uri=str(store_dir), port=_free_port())
    assert launched_argv[0][:3] == (sys.executable, "-m", "eyvan.track.tracker")
    fallback_sup.down()
    assert not live


def test_python_tracking_index_bounded_read_pool_rebuild_and_close(tmp_path: Path) -> None:
    store = LocalTrackingStore(tmp_path / "store")
    _put(store, "scalars", [{"step": 1, "t": 100.0, "v": {"loss": 0.5}}], run="r1")
    db_path = tmp_path / "pooled.sqlite3"
    index = TrackingIndex(db_path, max_read_connections=3)
    try:
        index.scan(store)
        # Sequential reads reuse the same single pooled connection object.
        seen_ids: set[int] = set()
        for _ in range(10):
            with index._read_connection() as conn:
                seen_ids.add(id(conn))
                assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 1
        assert len(seen_ids) == 1
        assert len(index._read_pool) == 1

        # Concurrent reads stay strictly bounded to max_read_connections=3.
        active = 0
        peak_active = 0
        guard = threading.Lock()
        all_ids: set[int] = set()

        def worker(_i: int) -> None:
            nonlocal active, peak_active
            with index._read_connection() as conn:
                with guard:
                    active += 1
                    peak_active = max(peak_active, active)
                    all_ids.add(id(conn))
                time.sleep(0.01)
                assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 1
                with guard:
                    active -= 1

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(worker, range(24)))
        assert peak_active <= 3
        assert len(all_ids) <= 3
        assert len(index._read_pool) <= 3

        # rebuild() invalidates stale pooled connections so readers see the replaced DB.
        pre_rebuild_ids = {id(c) for c in index._read_pool}
        _put(store, "scalars", [{"step": 2, "t": 101.0, "v": {"loss": 0.25}}], run="r1", seq=1)
        index.rebuild(store)
        assert len(index._read_pool) == 0
        with index._read_connection() as conn:
            assert id(conn) not in pre_rebuild_ids
            assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 2
    finally:
        index.close()

    assert len(index._read_pool) == 0
    with pytest.raises(sqlite3.ProgrammingError):
        with index._read_connection():
            pass
