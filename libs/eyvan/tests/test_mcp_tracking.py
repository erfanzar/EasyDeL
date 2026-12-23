# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tracking tools through MCP HTTP, real collaboration ACLs and a mock tracker."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from test_mcp_server import ADMIN, DEV_ALICE, _bearer, _call, _client

SCOPE = {"org_id": "acme", "project_id": "r"}
EXPERIMENTS = "/api/v1/collaboration/experiments"


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    runs = {}
    series = {}
    seen = []
    for i, rid in enumerate(("a", "b", "empty", "hidden")):
        runs[rid] = {
            "run_id": rid,
            "owner": "bob",
            "visibility": "private" if rid == "hidden" else "team",
            "group": "trial",
            "keys": ["loss"],
            "status": "running",
            "updated_at": i + 1,
            "summary": {"metric_metadata": {"loss": {"direction": "min", "unit": "nats", "version": 1}}},
            "config": {"train": {"lr": i + 1, "password": "not-for-agents"}, "env": {"lr": 777}},
            "errors": ["not-for-agents"],
        }
        series[rid] = [[0, 5], [1, i + 1], [2, i + 3]]
    series["empty"] = [[0, None], [1, "NaN"], [2, False]]

    def tracker(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path.removeprefix("/api/v1/tracking/runs")
        if not path:
            return httpx.Response(200, json={"runs": list(runs.values())})
        rid = path.split("/")[1]
        if rid not in runs:
            return httpx.Response(404, json={"detail": "not-for-agents"})
        if path.endswith(("/samples", "/series")):
            runs[rid].update(runs[rid].pop("on_metric_read", {}))
        if path.endswith("/samples"):
            params = request.url.params
            offset, limit = int(params["offset"]), int(params["limit"])
            samples = series[rid]
            return httpx.Response(
                200,
                json={
                    "run_id": rid,
                    "key": params["key"],
                    "revision": "a" * 64,
                    "offset": offset,
                    "samples": samples[offset : offset + limit],
                    "has_more": offset + limit < len(samples),
                    **runs[rid].get("sample_metadata", {}),
                },
            )
        if path.endswith("/series"):
            pts = series[rid]
            item = {"key": "loss", "points": pts, "total": len(pts), **runs[rid].get("series_metadata", {})}
            return httpx.Response(200, json={"series": [item]})
        return httpx.Response(200, json=runs[rid])

    http = _client(tracker_url="http://tracker.test", tracker_token="mock-tracker-credential")
    http.app.state.tracking_transport = httpx.MockTransport(tracker)
    return http, runs, series, seen


def test_compare_scoped_series_baseline_and_safe_projection(tracking):
    http, _, _, seen = tracking
    args = {"run_ids": ["a", "b", "empty"], "keys": ["loss", "absent"], "baseline": "b", "points": 3}
    failed, result = _call(http, "compare_runs", args, headers=_bearer(http, "alice"))
    assert not failed, result
    assert result["config_diff"] == [{"key": "train.lr", "values": {"a": 1, "b": 2, "empty": 3}}]
    loss = result["metrics"]["loss"]
    assert loss["direction"] == "min" and loss["coverage"] == 2
    a = loss["values"]["a"]
    assert (a["first"], a["first_step"], a["best"], a["best_step"], a["latest"], a["latest_step"]) == (5, 0, 1, 1, 3, 2)
    assert a["delta_vs_baseline"] == -1
    assert loss["values"]["empty"]["delta_vs_baseline"] is None
    assert result["metrics"]["absent"]["coverage"] == 0
    assert len(a["series"]) == 3
    assert all(r.url.params[k] == v for r in seen for k, v in SCOPE.items())
    assert all(r.url.params["points"] == "3" for r in seen if r.url.path.endswith("/series"))
    assert "not-for-agents" not in json.dumps(result) and "mock-tracker-credential" not in json.dumps(result)


@pytest.mark.parametrize("field,value", [("unit", "bits"), ("version", 2), ("direction", "max")])
def test_incompatible_metrics_are_not_compared_or_ranked(tracking, field, value):
    http, runs, _, _ = tracking
    runs["b"]["summary"]["metric_metadata"]["loss"][field] = value
    failed, result = _call(http, "compare_runs", {"run_ids": ["a", "b"]}, headers=DEV_ALICE)
    assert not failed and not result["metrics"]["loss"]["comparable"]
    assert result["metrics"]["loss"]["values"]["b"]["delta_vs_baseline"] is None
    eid = _experiment(http)
    failed, result = _call(http, "experiment_summary", {"experiment_id": eid}, headers=DEV_ALICE)
    assert not failed and result["leaderboard"] == []
    assert not result["comparable"]


def test_bucket_extrema_are_not_mislabeled_as_steps_or_means(tracking):
    http, runs, series, _ = tracking
    series["a"] = [[10, 5, 1, 7]]
    runs["a"]["series_metadata"] = {"downsampled": True, "total": 50}
    runs["a"]["latest_metrics"] = {"loss": 2.5}
    failed, result = _call(http, "compare_runs", {"run_ids": ["a"], "points": 1}, headers=DEV_ALICE)
    assert not failed, result
    a = result["metrics"]["loss"]["values"]["a"]
    assert a["best"] == 1 and a["best_step"] is None and a["first"] is None
    assert a["latest"] == 2.5 and a["latest_step"] is None and a["downsampled"]


def test_incompatible_series_metadata_disables_deltas(tracking):
    http, runs, _, _ = tracking
    runs["a"]["series_metadata"] = {"unit": "bits"}
    failed, result = _call(http, "compare_runs", {"run_ids": ["a", "b"]}, headers=DEV_ALICE)
    assert not failed and result["metrics"]["loss"]["values"]["b"]["delta_vs_baseline"] is None


def test_compare_preserves_json_budget_and_never_uses_time_as_step(tracking):
    http, _, series, _ = tracking
    series["a"] = [[i, i * 0.125] for i in range(2000)]
    args = {"run_ids": ["a"], "points": 2000, "x": "time"}
    failed, result = _call(http, "compare_runs", args, headers=DEV_ALICE)
    assert not failed, result
    values = result["metrics"]["loss"]["values"]["a"]
    assert values["latest_step"] is None and values["latest"] == 1999 * 0.125
    assert 0 < len(values["series"]) < 2000 and result["series_truncated"]


def test_compare_checks_access_and_does_not_forward_tracker_errors(tracking):
    http, _, _, seen = tracking
    for args, code in [
        ({"run_ids": ["a"], "org_id": "acme", "project_id": "foreign"}, 403),
        ({"run_ids": ["a", "hidden"]}, 403),
        ({"run_ids": ["missing"]}, 404),
    ]:
        failed, result = _call(http, "compare_runs", args, headers=DEV_ALICE)
        assert failed and result["status"] == code and "not-for-agents" not in json.dumps(result)
    assert not any(r.url.path.endswith("/series") for r in seen)


def test_private_overlay_prevents_even_reading_team_tracker_details(tracking):
    http, _, _, seen = tracking
    bob = {**DEV_ALICE, "X-Eyvan-User": "bob"}
    shared = http.patch("/api/v1/collaboration/runs/a", params=SCOPE, json={"visibility": "private"}, headers=bob)
    assert shared.status_code == 200, shared.text
    seen.clear()
    failed, result = _call(http, "compare_runs", {"run_ids": ["a"]}, headers=DEV_ALICE)
    assert failed and result["status"] == 403 and not seen
    failed, result = _call(http, "get_run_metrics", {"run_id": "a"}, headers=DEV_ALICE)
    assert failed and result["status"] == 403 and not seen


def test_legacy_tracking_tools_apply_visibility_and_page_visible_runs_only(tracking):
    http, _, _, seen = tracking
    failed, result = _call(http, "get_run_metrics", {"run_id": "hidden"}, headers=DEV_ALICE)
    assert failed and result["status"] == 403
    assert not any(r.url.path.endswith("/series") for r in seen)
    failed, first = _call(http, "list_runs", {"limit": 2}, headers=DEV_ALICE)
    assert not failed and len(first["runs"]) == 2 and first["next_cursor"]
    args = {"limit": 2, "cursor": first["next_cursor"]}
    failed, second = _call(http, "list_runs", args, headers=DEV_ALICE)
    assert not failed and second["next_cursor"] is None
    assert sorted(row["run_id"] for row in first["runs"] + second["runs"]) == ["a", "b", "empty"]
    assert _call(http, "list_runs", {**args, "status": "running"}, headers=DEV_ALICE)[0]
    assert _call(http, "list_runs", args, headers={**DEV_ALICE, "X-Eyvan-User": "bob"})[0]


def test_find_disconnected_workload_runs_checks_binding_even_if_old_tracker_ignores_filter(tracking):
    http, runs, _, seen = tracking
    for row in runs.values():
        row["workload_id"] = "wl_old"
    runs["empty"]["workload_conflict"] = True
    runs["wl_old"] = {"run_id": "wl_old", "workload_id": "wl_other"}
    runs["outside"] = {"run_id": "outside", "workload_id": "wl_old", "project_id": "elsewhere"}
    args = {"workload_id": "wl_old", "limit": 1}
    failed, first = _call(http, "list_runs", args, headers=DEV_ALICE)
    assert not failed and first["next_cursor"], first
    assert seen[-1].url.params["workload_id"] == "wl_old"
    failed, second = _call(http, "list_runs", args | {"cursor": first["next_cursor"]}, headers=DEV_ALICE)
    assert not failed and not second["next_cursor"]
    assert [row["run_id"] for row in first["runs"] + second["runs"]] == ["a", "b"]
    rest = http.get("/api/v1/tracking/runs", params=SCOPE | {"workload_id": "wl_old"}, headers=DEV_ALICE)
    assert [r["run_id"] for r in rest.json()["runs"]] == ["a", "b"]
    # Identical row IDs are not permission to move a cursor between filters.
    for key in ("empty", "hidden", "wl_old", "outside"):
        del runs[key]
    assert _call(http, "list_runs", {"cursor": first["next_cursor"]}, headers=DEV_ALICE)[0]
    seen.clear()
    for wid in ("", "../bad", False):
        assert _call(http, "list_runs", {"workload_id": wid}, headers=DEV_ALICE)[0]
    assert not seen


def test_ordinary_listing_filters_explicitly_foreign_runs_before_enrichment(tracking):
    http, runs, _, _ = tracking
    runs["a"]["org_id"] = "elsewhere"
    runs["b"]["project_id"] = "elsewhere"
    rest = http.get("/api/v1/tracking/runs", params=SCOPE, headers=DEV_ALICE)
    assert [r["run_id"] for r in rest.json()["runs"]] == ["empty"]
    failed, result = _call(http, "list_runs", {}, headers=DEV_ALICE)
    assert not failed and [r["run_id"] for r in result["runs"]] == ["empty"]


def test_metric_discovery_excludes_sensitive_series_and_arbitrary_summary(tracking):
    http, runs, _, _ = tracking
    runs["a"].update(
        keys=["loss", "train/api_key"],
        summary={"diagnostic": "not-for-agents", "loss": 0.1, "train/api_key": 987654},
        latest_metrics={"train/api_key": 987654},
    )
    for tool, args in (("get_run_metrics", {"run_id": "a"}), ("compare_runs", {"run_ids": ["a"]})):
        failed, result = _call(http, tool, args, headers=DEV_ALICE)
        assert not failed and "loss" in json.dumps(result)
        assert not any(value in json.dumps(result) for value in ("api_key", "987654", "not-for-agents"))
    runs["a"]["series_metadata"] = {"key": "train/api_key", "points": [[1, 987654]]}
    failed, result = _call(http, "get_run_metrics", {"run_id": "a", "keys": ["loss"]}, headers=DEV_ALICE)
    assert "987654" not in json.dumps(result) and "api_key" not in json.dumps(result)


def test_sensitive_metric_filters_and_raw_tracker_bridge_are_refused_before_fetch(tracking):
    http, _, _, seen = tracking
    for tool, args in (
        ("get_run_metrics", {"run_id": "a", "keys": ["secret"], "raw": True}),
        ("get_run_metrics", {"run_id": "a", "x": "env/auth"}),
        ("compare_runs", {"run_ids": ["a"], "keys": ["private_key"]}),
        ("compare_runs", {"run_ids": ["a"], "x": "token"}),
        ("experiment_summary", {"experiment_id": "a", "metric": "secret"}),
        ("eyvan_api_get", {"path": "/api/v1/tracking/runs/a"}),
        ("eyvan_api_get", {"path": "/api/v1/tracking/runs/missing"}),
        ("eyvan_api_get", {"path": "/api/v1/tracking/runs/a/samples", "query": {"key": "secret"}}),
    ):
        failed, result = _call(http, tool, args, headers=DEV_ALICE)
        assert failed and result["status"] in {400, 403} and "not-for-agents" not in json.dumps(result)
        assert not seen


def test_run_metrics_reduce_series_before_losing_run_and_key_identity(tracking):
    http, _, series, _ = tracking
    series["a"] = [[i, i * 0.125, i * 0.125, i * 0.125] for i in range(1000)]
    failed, result = _call(http, "get_run_metrics", {"run_id": "a", "points": 1000}, headers=DEV_ALICE)
    assert not failed and result["run"]["run_id"] == "a"
    row = result["series"][0]
    assert row["key"] == "loss" and row["total"] == 1000 and result["series_truncated"]
    assert 1 < len(row["points"]) < 1000 and row["points"][-1][0] == 999


def test_invalid_inputs_are_rejected_before_fetching(tracking):
    http, _, _, seen = tracking
    for change in (
        {"run_ids": []},
        {"run_ids": ["../bad"]},
        {"run_ids": ["a"] * 13},
        {"keys": ["loss"] * 33},
        {"keys": [False]},
        {"points": 2001},
        {"points": True},
        {"baseline": "b"},
        {"x": "bad?"},
    ):
        failed, result = _call(http, "compare_runs", {"run_ids": ["a"], **change}, headers=DEV_ALICE)
        assert failed and result["status"] == 400, change
    for change in ({"experiment_id": "a/leaderboard"}, {"cursor": "-1"}, {"limit": 0}, {"metric": []}):
        failed, result = _call(http, "experiment_summary", {"experiment_id": "a", **change}, headers=DEV_ALICE)
        assert failed and result["status"] == 400, change
    assert not seen


def test_raw_metrics_page_unbucketed_samples_and_recheck_grants(tracking):
    http, runs, series, seen = tracking
    series["a"] = [[1, 0, 7, 0.1, 2], [1, 1, 7, 0.2, None], [2, 0, 7, 0.3, 5]]
    args = {"run_id": "a", "keys": ["loss"], "raw": True, "limit": 2}
    failed, first = _call(http, "get_run_metrics", args, headers=DEV_ALICE)
    assert not failed and first["samples"] == series["a"][:2] and first["next_cursor"]
    assert first["downsampled"] is False and first["key"] == "loss"
    more = {**args, "cursor": first["next_cursor"], "limit": 1}
    failed, last = _call(http, "get_run_metrics", more, headers=DEV_ALICE)
    assert not failed and last["samples"] == series["a"][2:] and last["next_cursor"] is None
    assert [r.url.params["offset"] for r in seen if r.url.path.endswith("/samples")] == ["0", "2"]
    assert not any(r.url.path.endswith("/series") for r in seen)
    for changed in ({"run_id": "b"}, {"keys": ["reward"]}, {"raw": False}):
        assert _call(http, "get_run_metrics", {**more, **changed}, headers=DEV_ALICE)[0]
    assert _call(http, "get_run_metrics", more, headers={**DEV_ALICE, "X-Eyvan-User": "bob"})[0]
    runs["a"]["sample_metadata"] = {"revision": "b" * 64}
    failed, stale = _call(http, "get_run_metrics", more, headers=DEV_ALICE)
    assert failed and stale["status"] == 409 and "samples" not in stale
    runs["a"]["visibility"] = "private"
    seen.clear()
    failed, denied = _call(http, "get_run_metrics", more, headers=DEV_ALICE)
    assert failed and denied["status"] == 403 and not any(r.url.path.endswith("/samples") for r in seen)


def test_raw_metrics_reject_invalid_options_and_malformed_pages(tracking):
    http, runs, series, seen = tracking
    args = {"run_id": "a", "keys": ["loss"], "raw": True}
    for change in ({"keys": None}, {"keys": ["a", "b"]}, {"points": 2}, {"x": "time"}, {"limit": 101}, {"raw": 1}):
        failed, error = _call(http, "get_run_metrics", {**args, **change}, headers=DEV_ALICE)
        assert failed and error["status"] == 400
    assert not seen
    series["a"] = [[1, 0, 17, 0.5, 5]]
    for bad in (
        {"key": "wrong"},
        {"run_id": "b"},
        {"offset": False},
        {"samples": [], "has_more": True},
        {"samples": [[0, 0, 0, 0, "not-for-agents"]]},
        {"revision": "not-for-agents"},
    ):
        runs["a"]["sample_metadata"] = bad
        failed, error = _call(http, "get_run_metrics", args, headers=DEV_ALICE)
        assert failed and error["status"] == 502 and "not-for-agents" not in json.dumps(error)


@pytest.mark.parametrize("change", [{"workload_id": "new-writer"}, {"workload_conflict": True}])
@pytest.mark.parametrize("mode", ["series", "raw", "compare"])
def test_binding_drift_during_metric_read_is_not_attributed_or_compared(tracking, mode, change):
    http, runs, series, _ = tracking
    runs["a"].update(workload_id="original-writer", on_metric_read=change)
    if mode == "compare":
        failed, error = _call(http, "compare_runs", {"run_ids": ["a", "b"]}, headers=DEV_ALICE)
        assert failed and error["status"] == 409 and "metrics" not in error
        return
    if mode == "raw":
        series["a"] = [[1, 0, 7, 0.1, 2]]
    args = {"run_id": "a", "keys": ["loss"], "raw": mode == "raw"}
    failed, metrics = _call(http, "get_run_metrics", args, headers=DEV_ALICE)
    assert not failed and metrics["samples" if mode == "raw" else "series"]
    assert metrics["run"]["workload_id"] is None and metrics["run"]["workload_conflict"] is True


def test_mixed_workloads_cannot_supply_manifests_or_ranked_evidence(tracking):
    http, runs, _, _ = tracking
    runs["a"].update(workload_id="not-the-only-writer", workload_conflict=True)
    for tool, args in (("run_manifest", {"run_id": "a"}), ("compare_runs", {"run_ids": ["a", "b"]})):
        failed, error = _call(http, tool, args, headers=DEV_ALICE)
        assert failed and error["status"] == 409
    failed, metrics = _call(http, "get_run_metrics", {"run_id": "a"}, headers=DEV_ALICE)
    assert not failed and metrics["run"]["workload_conflict"] and metrics["run"]["workload_id"] is None
    failed, listing = _call(http, "list_runs", {}, headers=DEV_ALICE)
    assert not failed and "not-the-only-writer" not in json.dumps(listing)
    failed, board = _call(http, "experiment_summary", {"experiment_id": _experiment(http)}, headers=DEV_ALICE)
    assert not failed and not board["comparable"] and not board["leaderboard"]
    assert next(row for row in board["runs"] if row["run_id"] == "a")["latest"] is None


def test_experiment_pages_bind_account_experiment_metric_and_order(tracking):
    http, _, series, _ = tracking
    args = {"experiment_id": _experiment(http), "limit": 1}
    failed, page = _call(http, "experiment_summary", args, headers=DEV_ALICE)
    assert not failed and page["next_cursor"]
    more = {**args, "cursor": page["next_cursor"]}
    assert _call(http, "experiment_summary", more, headers={**DEV_ALICE, "X-Eyvan-User": "bob"})[0]
    assert _call(http, "experiment_summary", {**more, "metric": "reward"}, headers=DEV_ALICE)[0]
    second = _experiment(http, name="second")
    assert _call(http, "experiment_summary", {**more, "experiment_id": second}, headers=DEV_ALICE)[0]
    series["b"] = [[0, 0.1]]
    assert _call(http, "experiment_summary", more, headers=DEV_ALICE)[0]


def test_run_page_refuses_changed_order_instead_of_skipping_new_front_row(tracking):
    http, runs, _, _ = tracking
    failed, page = _call(http, "list_runs", {"limit": 1}, headers=DEV_ALICE)
    assert not failed and page["next_cursor"]
    runs["a"] = runs.pop("a")
    assert _call(http, "list_runs", {"cursor": page["next_cursor"]}, headers=DEV_ALICE)[0]


def test_raw_metrics_real_tracker_preserves_duplicate_steps_and_invalidates_late_insert(tmp_path, monkeypatch):
    from eyvan.track._format import SegmentName, encode_segment
    from eyvan.track._store import LocalTrackingStore
    from eyvan.track.tracker import TrackingIndex, create_tracker_app

    monkeypatch.setenv("HOME", str(tmp_path))
    store = LocalTrackingStore(tmp_path / "runs")
    name = SegmentName(1, 0, "aaaaaaaaaaaa", 1).filename
    store.put("acme/r/a/meta/" + name, encode_segment([{"op": "start", "t": 1, "owner": "alice"}]))
    events = [{"step": 0, "t": i + 1, "v": {"loss": i}} for i in range(103)]
    store.put("acme/r/a/scalars/" + name, encode_segment(events))
    with TrackingIndex(tmp_path / "tracker.sqlite") as index:
        index.scan(store)
        http = _client(tracker_url="http://tracker.test", tracker_token="mock-tracker-credential")
        tracker = create_tracker_app(store, index, token="mock-tracker-credential")
        http.app.state.tracking_transport = httpx.ASGITransport(app=tracker)
        args = {"run_id": "a", "keys": ["loss"], "raw": True, "limit": 100}
        failed, first = _call(http, "get_run_metrics", args, headers=DEV_ALICE)
        assert not failed, first
        assert len(first["samples"]) == 100
        more = {**args, "cursor": first["next_cursor"]}
        failed, last = _call(http, "get_run_metrics", more, headers=DEV_ALICE)
        assert not failed and last["next_cursor"] is None
        assert first["samples"] + last["samples"] == [[1, 0, 0, i + 1, i] for i in range(103)]
        late = SegmentName(1, 0, "aaaaaaaaaaaa", 0).filename
        store.put("acme/r/a/scalars/" + late, encode_segment(events[:1]))
        index.scan(store)
        failed, stale = _call(http, "get_run_metrics", more, headers=DEV_ALICE)
        assert failed and stale["status"] == 409


@pytest.fixture
def split_projects(tmp_path, monkeypatch):
    """A job in acme/r whose runs are tracked elsewhere; alice may read only r, lab and vault."""
    monkeypatch.setenv("HOME", str(tmp_path))
    run = {"run_id": "wl_1", "workload_id": "wl_1", "owner": "bob", "status": "running", "keys": ["loss"]}
    tracked = {
        ("acme", "lab"): {**run, "visibility": "team"},
        ("acme", "vault"): {**run, "visibility": "private"},
        ("acme", "foreign"): {**run, "visibility": "team"},
    }
    seen = []

    def tracker(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        scope = params["org_id"], params["project_id"]
        seen.append(scope)
        row = tracked.get(scope)
        path = request.url.path.removeprefix("/api/v1/tracking/runs")
        if not path:
            return httpx.Response(200, json={"runs": [row] if row else []})
        if row is None or path.split("/")[1] != row["run_id"]:
            return httpx.Response(404, json={"detail": "not-for-agents"})
        if path.endswith("/series"):
            return httpx.Response(200, json={"series": [{"key": "loss", "points": [[1, 0.5]], "total": 1}]})
        return httpx.Response(200, json=row)

    http = _client(tracker_url="http://tracker.test", tracker_token="mock-tracker-credential")
    http.app.state.tracking_transport = httpx.MockTransport(tracker)
    alice = _bearer(http, "alice")
    paths = ["acme", *(f"acme/projects/{name}" for name in ("r", "lab", "vault", "foreign"))]
    for path in paths:
        headers = {**ADMIN, "Idempotency-Key": path}
        made = http.put(f"/api/v1/organizations/{path}", json={"owner": "root"}, headers=headers)
        assert made.is_success, made.text
    for name in ("lab", "vault"):
        grant = {"role": "project_viewer", "org_id": "acme", "project_id": name}
        headers = {**ADMIN, "Idempotency-Key": f"grant-{name}"}
        issued = http.post("/api/v1/grants", json={"subject": "alice", "grant": grant}, headers=headers)
        assert issued.is_success, issued.text
    return http, alice, seen


def test_workload_lookup_names_the_other_project_that_tracks_it(split_projects):
    http, alice, seen = split_projects
    args = {**SCOPE, "workload_id": "wl_1"}
    failed, page = _call(http, "list_runs", args, headers=alice)
    assert not failed and page["runs"] == []
    # Neither the inaccessible project nor the one holding only a private run is named.
    assert page["tracked_in"] == [{"org_id": "acme", "project_id": "lab"}]
    assert ("acme", "foreign") not in seen
    failed, found = _call(http, "list_runs", args | page["tracked_in"][0], headers=alice)
    assert not failed and [r["run_id"] for r in found["runs"]] == ["wl_1"] and "tracked_in" not in found
    failed, page = _call(http, "list_runs", args, headers=ADMIN)
    assert not failed and [s["project_id"] for s in page["tracked_in"]] == ["foreign", "lab", "vault"]


def test_workload_hint_sees_the_same_older_visible_run_as_direct_listing(split_projects):
    http, alice, seen = split_projects
    run = {"workload_id": "wl_1", "owner": "bob", "status": "finished"}
    private = [{**run, "run_id": f"private{i}", "visibility": "private"} for i in range(200)]

    def tracker(request):
        params = request.url.params
        project = params["project_id"]
        seen.append((params["org_id"], project))
        rows = []
        if project == "lab":
            rows = [*private, {**run, "run_id": "older", "visibility": "team"}]
        elif project == "vault":
            rows = [*private, {**run, "run_id": "wrong-scope", "project_id": "lab"}]
        return httpx.Response(200, json={"runs": rows[: int(params["limit"])]})

    http.app.state.tracking_transport = httpx.MockTransport(tracker)
    args = {**SCOPE, "workload_id": "wl_1", "limit": 1, "status": "finished"}
    lab = {"org_id": "acme", "project_id": "lab"}
    failed, direct = _call(http, "list_runs", args | lab, headers=alice)
    assert not failed and [row["run_id"] for row in direct["runs"]] == ["older"]
    failed, page = _call(http, "list_runs", args, headers=alice)
    assert not failed and page["runs"] == [] and page.get("tracked_in") == [lab]
    assert ("acme", "foreign") not in seen and "private" not in json.dumps(page)


def test_workload_probes_bound_concurrency_without_skipping_projects(split_projects):
    http, _, _ = split_projects
    for i in range(6):
        path = f"acme/projects/extra{i}"
        headers = {**ADMIN, "Idempotency-Key": path}
        made = http.put(f"/api/v1/organizations/{path}", json={"owner": "root"}, headers=headers)
        assert made.is_success, made.text
    active = peak = 0
    seen = set()

    async def tracker(request):
        nonlocal active, peak
        seen.add(request.url.params["project_id"])
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, json={"runs": []})

    http.app.state.tracking_transport = httpx.MockTransport(tracker)
    failed, page = _call(http, "list_runs", {**SCOPE, "workload_id": "wl_1"}, headers=ADMIN)
    assert not failed and "tracked_in" not in page
    assert {f"extra{i}" for i in range(6)} <= seen
    assert peak <= 4


@pytest.mark.parametrize(
    "tool,args",
    [
        ("get_run_metrics", {"run_id": "wl_1"}),
        ("get_run_metrics", {"run_id": "wl_1", "keys": ["loss"], "raw": True}),
        ("compare_runs", {"run_ids": ["wl_1"]}),
        ("run_manifest", {"run_id": "wl_1"}),
        ("profile_summary", {"run_id": "wl_1", "attempt": 1}),
    ],
)
def test_missing_run_error_names_only_visible_projects(split_projects, tool, args):
    http, alice, seen = split_projects
    failed, error = _call(http, tool, {**SCOPE, **args}, headers=alice)
    assert failed and error["status"] == 404 and "acme/lab" in error["error"]
    assert not any(word in json.dumps(error) for word in ("foreign", "vault", "not-for-agents"))
    assert ("acme", "foreign") not in seen


def test_metrics_are_readable_in_the_named_project(split_projects):
    http, alice, _ = split_projects
    args = {"org_id": "acme", "project_id": "lab", "run_id": "wl_1"}
    failed, metrics = _call(http, "get_run_metrics", args, headers=alice)
    assert not failed and metrics["series"][0]["points"] == [[1, 0.5]]


def test_absent_runs_and_unfiltered_listings_gain_no_hint(split_projects):
    http, alice, seen = split_projects
    failed, page = _call(http, "list_runs", SCOPE, headers=alice)
    assert not failed and "tracked_in" not in page and set(seen) == {("acme", "r")}
    failed, page = _call(http, "list_runs", {**SCOPE, "workload_id": "wl_absent"}, headers=alice)
    assert not failed and page["runs"] == [] and "tracked_in" not in page
    failed, error = _call(http, "get_run_metrics", {**SCOPE, "run_id": "absent"}, headers=alice)
    assert failed and error["status"] == 404 and error["error"] == "Tracking request failed"


def _experiment(http, **extra):
    body = {**SCOPE, "name": "trial", "metric_key": "loss", "group_filter": "trial", "pinned_baseline_run_id": "hidden"}
    response = http.post(EXPERIMENTS, headers=DEV_ALICE, json={**body, **extra})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_experiment_pages_only_visible_runs_and_ranks_finite_scores(tracking):
    http, runs, _, seen = tracking
    runs["a"]["latest_metrics"] = {"reward": 42}
    eid = _experiment(http, description="not-for-agents")
    args = {"experiment_id": eid, "limit": 2}
    failed, result = _call(http, "experiment_summary", args, headers=DEV_ALICE)
    assert not failed, result
    assert result["rules"]["goal"] == "min" and result["rules"]["metric_key"] == "loss"
    assert [r["run_id"] for r in result["leaderboard"]] == ["a", "b"]
    assert result["activity"]["running_count"] == 3
    assert "hidden" not in json.dumps(result) and "not-for-agents" not in json.dumps(result)
    assert not any("hidden" in r.url.path for r in seen)
    failed, page = _call(http, "experiment_summary", {**args, "cursor": result["next_cursor"]}, headers=DEV_ALICE)
    assert not failed and page["next_cursor"] is None and page["leaderboard"] == []
    assert [r["run_id"] for r in page["runs"]] == ["empty"]
    failed, other = _call(http, "experiment_summary", {**args, "metric": "reward"}, headers=DEV_ALICE)
    assert not failed and other["leaderboard"] == [] and other["runs"][0]["latest"] == 42


def test_private_experiment_refused_before_tracker_lookup(tracking):
    http, _, _, seen = tracking
    eid = _experiment(http, visibility="private")
    failed, result = _call(http, "experiment_summary", {"experiment_id": eid}, headers=_bearer(http, "bob"))
    assert failed and result["status"] == 403 and not seen
