# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""MCP pagination must not advance a cursor past records left out of the reply."""

import pytest
from test_mcp_server import DEV_ALICE, HELLO, _bearer, _call, _client
from test_mcp_server import _isolated_home as _isolated_home

from eyvan.server.service.errors import LogCursorRejectedError


def _submit(http, name, headers=DEV_ALICE):
    failed, receipt = _call(http, "submit_workload", {"spec": {**HELLO, "name": name}}, headers=headers)
    assert not failed, receipt
    return receipt["workload"]["id"]


def test_workload_list_cursor_survives_front_insert_and_rejects_mixed_scope() -> None:
    http = _client()
    ids = [_submit(http, f"n-{i}") for i in range(3)]
    failed, page = _call(http, "list_workloads", {"limit": 2}, headers=DEV_ALICE)
    assert not failed and page["total"] == 3
    assert [row["id"] for row in page["workloads"]] == ids[:0:-1]
    _submit(http, "new")
    args = {"cursor": page["next_cursor"], "limit": 2}
    failed, rest = _call(http, "list_workloads", args, headers=DEV_ALICE)
    assert not failed and [row["id"] for row in rest["workloads"]] == ids[:1] and rest["next_cursor"] is None
    for filters in ({"state": "pending"}, {"cursor": "bad"}, {"limit": True}):
        failed, detail = _call(http, "list_workloads", {**args, **filters}, headers=DEV_ALICE)
        assert failed and detail["status"] == 400
    bob = {**DEV_ALICE, "X-Eyvan-User": "bob"}
    assert _call(http, "list_workloads", args, headers=bob)[0]


def test_workload_sections_and_summary_links() -> None:
    http = _client()
    wid = _submit(http, "example")
    for section in ("summary", "resources", "recovery"):
        failed, doc = _call(http, "get_workload", {"workload_id": wid, "section": section}, headers=DEV_ALICE)
        assert not failed and doc["id"] == wid and doc["state"] == "pending" and "execution" not in str(doc)
        if section == "recovery":
            assert doc["spec"]["max_preemption_retries"] == 10
    assert _call(http, "get_workload", {"workload_id": wid, "section": "unknown"}, headers=DEV_ALICE)[0]


def test_log_page_retries_smaller_read_without_skipping_records(monkeypatch) -> None:
    http = _client()
    alice, bob = _bearer(http, "alice"), _bearer(http, "bob", project="s")
    wid = _submit(http, "first", alice)
    other = _submit(http, "second", alice)
    calls = []

    async def page(workload_id, *, after, limit):
        calls.append((workload_id, after, limit))
        start = int(after or 0)
        rows = [{"message": f"{i}:" + "λ" * 6000, "rank": 0} for i in range(start, min(start + limit, 4))]
        return {"attempt": 1, "records": rows, "next_cursor": str(start + len(rows)), "missing_ranks": [2]}

    monkeypatch.setattr(http.app.state.controller, "workload_log_page", page)
    args = {"workload_id": wid, "limit": 4}
    failed, first = _call(http, "get_workload_logs", args, headers=alice)
    assert not failed and first["missing_ranks"] == [2]
    assert 0 < len(first["records"]) < 4 and first["next_cursor"]
    args["cursor"] = first["next_cursor"]
    before = len(calls)
    assert _call(http, "get_workload_logs", args, headers=bob)[0]
    assert _call(http, "get_workload_logs", {**args, "workload_id": other}, headers=alice)[0]
    assert _call(http, "get_workload_logs", {**args, "tail": 4}, headers=alice)[0]
    assert len(calls) == before
    failed, second = _call(http, "get_workload_logs", args, headers=alice)
    assert not failed
    assert [r["message"][0] for r in first["records"] + second["records"]] == list("0123")


@pytest.mark.parametrize("mode", ["record", "invalid", "unavailable"])
def test_unreadable_log_page_is_not_a_job_failure_or_a_successful_advance(mode, monkeypatch) -> None:
    http = _client()
    wid = _submit(http, "logs")

    async def page(workload_id, *, after, limit):
        if mode == "invalid":
            raise LogCursorRejectedError(
                reason="wrong_rank", detail="bad cursor", incompatible=True, workload_id=wid, attempt=1
            )
        if mode == "unavailable":
            return {"unavailable": True, "records": [], "detail": "not ready", "next_cursor": ""}
        return {"records": [{"message": "a" * 30000}], "next_cursor": "next"}

    monkeypatch.setattr(http.app.state.controller, "workload_log_page", page)
    failed, reply = _call(http, "get_workload_logs", {"workload_id": wid, "limit": 1}, headers=DEV_ALICE)
    assert not reply.get("next_cursor")
    if mode == "unavailable":
        assert not failed and reply["unavailable"] and reply["state"] == "pending"
    else:
        assert failed and reply["status"] == (409 if mode == "invalid" else 413)
