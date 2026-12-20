# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from unittest.mock import Mock

import pytest

from eyvan.assistant_knowledge import get_full_catalog
from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError

USER = Principal(subject="alice")
SCOPE = McpScope("org", "project")


@pytest.fixture
def catalog():
    from eyvan.server.api import mcp_benchmarks

    return mcp_benchmarks


async def test_default_page_and_canonical_validation(catalog):
    svc = Mock()
    page = await catalog.list_benchmarks(svc, USER, SCOPE, {})
    svc.authorizer.require.assert_called_once_with(USER, Permission.READ, org_id="org", project_id="project")
    row = next(item for item in page["benchmarks"] if item["id"] == "aime25")
    assert row["display_name"] == "AIME 2025"
    assert row["backend"] == row["runner"] == "api"
    assert row["dataset"] == "opencompass/AIME2025"
    assert row["primary_metric"] == "avg_at_k"
    assert row["requires_code_execution"] is False
    for key in ("task_version", "dependencies", "metric_direction", "data_access", "supported_modes"):
        assert row[key] == "unknown"
    catalog.validate_benchmarks(["aime25", "mmlu"])
    for invalid in ("aime-2025", "not-a-task"):
        with pytest.raises(McpToolError, match="Unknown benchmark") as error:
            catalog.validate_benchmarks(["aime25", invalid])
        assert error.value.status == 400


async def test_filters_and_prerequisites(catalog):
    args = {"search": "TBench_2_1", "backend": "HARBOR"}
    page = await catalog.list_benchmarks(Mock(), USER, SCOPE, args)
    assert page["total"] == 1 and page["next_cursor"] is None
    (row,) = page["benchmarks"]
    assert row["id"] == "terminal_bench_2_1"
    assert row["requires_docker"] is row["requires_code_execution"] is True
    assert row["default_agent"] == "claude-code"
    empty = await catalog.list_benchmarks(Mock(), USER, SCOPE, {**args, "backend": "api"})
    assert empty["benchmarks"] == [] and empty["total"] == 0


async def test_pages_are_bounded_and_complete(catalog):
    expected = [entry["id"] for entry in get_full_catalog()["benchmarks"]]
    seen = []
    cursor = None
    while True:
        page = await catalog.list_benchmarks(Mock(), USER, SCOPE, {"limit": 50, "cursor": cursor})
        assert fits_result(page) and page["total"] == len(expected)
        assert page["benchmarks"]
        seen.extend(row["id"] for row in page["benchmarks"])
        assert len(set(seen)) == len(seen)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == expected


async def test_cursor_bound_to_subject_scope_and_filters(catalog):
    svc = Mock()
    args = {"limit": 1, "search": "aime", "backend": "api"}
    first = await catalog.list_benchmarks(svc, USER, SCOPE, args)
    args["cursor"] = first["next_cursor"]
    second = await catalog.list_benchmarks(svc, USER, SCOPE, args)
    assert second["benchmarks"][0]["id"] == "aime25"
    assert svc.authorizer.require.call_count == 2
    for user, scope, changes in (
        (Principal(subject="bob"), SCOPE, {}),
        (USER, McpScope("other", "project"), {}),
        (USER, McpScope("org", "other"), {}),
        (USER, SCOPE, {"search": "math"}),
        (USER, SCOPE, {"backend": "harbor"}),
        (USER, SCOPE, {"cursor": "broken"}),
    ):
        with pytest.raises((ValueError, McpToolError), match="cursor"):
            await catalog.list_benchmarks(svc, user, scope, {**args, **changes})


@pytest.mark.parametrize("args", [{"limit": True}, {"limit": 0}, {"limit": 1000}, {"backend": 3}, {"search": " "}])
async def test_invalid_args(catalog, args):
    with pytest.raises(McpToolError) as error:
        await catalog.list_benchmarks(Mock(), USER, SCOPE, args)
    assert error.value.status == 400


async def test_catalog_metadata_and_malformed_catalog(catalog, monkeypatch):
    entry = {
        "id": "example",
        "task_version": "2",
        "backend": "custom",
        "dependencies": ["package"],
        "metric_direction": "minimize",
        "data_access": "restricted",
        "supported_modes": ["offline"],
        "prerequisites": ["approval"],
    }
    monkeypatch.setattr(catalog, "get_full_catalog", lambda: {"benchmarks": [entry]})
    page = await catalog.list_benchmarks(Mock(), USER, SCOPE, {"backend": "custom"})
    assert entry.items() <= page["benchmarks"][0].items()
    entry.clear()
    with pytest.raises(McpToolError) as error:
        catalog.validate_benchmarks(["example"])
    assert error.value.status == 503
