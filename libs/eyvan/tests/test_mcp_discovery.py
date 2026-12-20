# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Agent discovery and bounded projections over the existing stateless HTTP endpoint."""

from dataclasses import replace

import pytest
from test_mcp_server import DEV_ALICE, _call, _client, _rpc

from eyvan import records as rec
from eyvan.server.api import mcp_api_bridge, mcp_routes

pytestmark = pytest.mark.fast


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client(controller_enabled=False)


def test_catalogue_detail_by_route_template_never_dispatches(http):
    tools = _rpc(http, "tools/list", {}, headers=DEV_ALICE).json()["result"]["tools"]
    tool = next(t for t in tools if t["name"] == "eyvan_api_operations")
    assert tool["annotations"]["readOnlyHint"]
    assert {"method", "path", "section"} <= tool["inputSchema"]["properties"].keys()
    route = {"method": "POST", "path": "/api/v1/workloads"}
    failed, body = _call(http, tool["name"], route | {"section": "body"}, headers=DEV_ALICE)
    assert not failed and body["total"] == 1
    (op,) = body["operations"]
    assert op["path"] == route["path"] and op["body_required"] and "spec" in str(op["body_schema"])
    assert "parameters" not in op
    path = "/api/v1/workloads/{workload_id}/cancel"
    query = {"method": "POST", "path": path, "section": "parameters"}
    failed, params = _call(http, tool["name"], query, headers=DEV_ALICE)
    assert not failed and params["total"] == 1
    (op,) = params["operations"]
    assert op["parameters"][0]["name"] == "workload_id" and "body_schema" not in op
    failed, hidden = _call(http, tool["name"], route | {"path": "/api/v1/mcp"}, headers=DEV_ALICE)
    assert not failed and hidden["operations"] == []
    assert _call(http, "list_workloads", {}, headers=DEV_ALICE)[1]["total"] == 0


def test_named_lists_keep_small_legacy_results_and_bind_pages_to_the_visible_set(http, monkeypatch):
    fleets = ["east", "north", "south", "west"]

    async def visible(principal, *, org_id, project_id):
        return list(fleets)

    monkeypatch.setattr(http.app.state.service, "list_submit_fleets", visible)
    assert _call(http, "list_fleets", {}, headers=DEV_ALICE) == (False, fleets)
    failed, page = _call(http, "list_fleets", {"limit": 2}, headers=DEV_ALICE)
    assert not failed and page["items"] == fleets[:2] and page["total"] == 4
    cont = {"cursor": page["next_cursor"]}
    failed, second = _call(http, "list_fleets", cont, headers=DEV_ALICE)
    assert not failed and second["items"] == fleets[2:] and second["next_cursor"] is None
    for changed in ({"X-Eyvan-User": "bob"}, {"X-Eyvan-Project": "changed"}):
        failed, detail = _call(http, "list_fleets", cont, headers=DEV_ALICE | changed)
        assert failed and detail["status"] == 400
    fleets.pop(0)
    failed, detail = _call(http, "list_fleets", cont, headers=DEV_ALICE)
    assert failed and "cursor" in detail["error"].lower()
    for bad in ({"limit": 0}, {"limit": True}, {"limit": 101}, {"cursor": "bad"}):
        failed, detail = _call(http, "list_fleets", bad, headers=DEV_ALICE)
        assert failed and detail["status"] == 400


def test_catalogue_continuation_belongs_to_the_original_account_and_scope(http):
    failed, page = _call(http, "eyvan_api_operations", {"limit": 1}, headers=DEV_ALICE)
    assert not failed and page["next_cursor"]
    args = {"limit": 2, "cursor": page["next_cursor"]}
    for changed in ({"X-Eyvan-User": "bob"}, {"X-Eyvan-Project": "changed"}):
        failed, detail = _call(http, "eyvan_api_operations", args, headers=DEV_ALICE | changed)
        assert failed and detail["status"] == 400
    assert not _call(http, "eyvan_api_operations", args, headers=DEV_ALICE)[0]


@pytest.mark.anyio
async def test_catalogue_rejects_changed_ambiguous_grants(http):
    service = http.app.state.service
    caller = rec.Principal(subject="alice", grants=())
    scope = mcp_routes.McpScope(None, None, candidates=(("a", "one"), ("a", "two")), app=http.app)
    name = "eyvan_api_operations"
    page = await mcp_routes.TOOLS[name].handler(service, caller, scope, {"limit": 1})
    changed = replace(scope, candidates=(("b", "one"), ("b", "two")))
    with pytest.raises(mcp_api_bridge.ApiBridgeError, match="cursor"):
        await mcp_routes.TOOLS[name].handler(service, caller, changed, {"cursor": page["next_cursor"]})


def test_catalogue_cannot_lose_operations_or_cursor_after_redaction(http):
    plane = _client(controller_enabled=False, tracker_token="test-val")
    base = mcp_api_bridge.catalogue(plane.app).operations[0]
    ops = tuple(
        replace(base, path=f"/api/v1/test/{i}", area="sample", description="", summary="test-val" * 715)
        for i in range(3)
    )
    other = tuple(replace(base, area=f"catalogue-area-{i:04d}", path=f"/api/v1/other/{i}") for i in range(108))
    plane.app.state.mcp_api_catalogue = mcp_api_bridge.Catalogue(ops + other, {})
    args = {"section": "summary", "area": "sample"}
    seen = []
    while True:
        failed, doc = _call(plane, "eyvan_api_operations", args, headers=DEV_ALICE)
        assert not failed and "truncated" not in doc and doc["shown"] > 0
        seen.extend(row["path"] for row in doc["operations"])
        assert len(seen) <= len(ops)
        if not doc["next_cursor"]:
            break
        args["cursor"] = doc["next_cursor"]
    assert seen == [op.path for op in ops]


def test_page_sizing_includes_final_request_specific_redaction(http, monkeypatch):
    tracker = "test-val"
    plane = _client(controller_enabled=False, tracker_token=tracker)
    fleets = [f"zone-{i:03d}-" + tracker * 18 for i in range(100)]

    async def visible(principal, *, org_id, project_id):
        return fleets

    monkeypatch.setattr(plane.app.state.service, "list_submit_fleets", visible)
    failed, first = _call(plane, "list_fleets", {"limit": 100}, headers=DEV_ALICE)
    assert not failed and first.get("next_cursor") and first["items"]
    args = {"limit": 100, "cursor": first["next_cursor"]}
    failed, last = _call(plane, "list_fleets", args, headers=DEV_ALICE)
    assert not failed and last["next_cursor"] is None
    assert first["items"] + last["items"] == [name.replace(tracker, "<redacted>") for name in fleets]


def test_oversized_legacy_list_auto_pages_without_losing_rows(http, monkeypatch):
    fleets = [f"zone-{i:04d}-" + "a" * 80 for i in range(220)]

    async def visible(principal, *, org_id, project_id):
        return fleets

    monkeypatch.setattr(http.app.state.service, "list_submit_fleets", visible)
    seen = []
    args = {}
    while True:
        failed, page = _call(http, "list_fleets", args, headers=DEV_ALICE)
        assert not failed and "truncated" not in page and page["items"]
        seen.extend(page["items"])
        assert len(seen) <= len(fleets)
        if not page["next_cursor"]:
            break
        args = {"cursor": page["next_cursor"], "limit": 100}
    assert seen == fleets
