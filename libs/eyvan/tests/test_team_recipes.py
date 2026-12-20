# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Dashboard-free recipe handoff. No controller, worker, secret lookup or external HTTP."""

import json
from pathlib import Path

from click.testing import CliRunner
from starlette.testclient import TestClient
from test_mcp_cli import _session
from test_mcp_server import ADMIN, ORIGIN, _bearer, _call, _client

from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.commands.mcp import mcp

RECIPE = {"name": "team-smoke", "command": "echo team-smoke"}


def test_quickstart_shares_only_the_fixed_public_draft():
    guide = (Path(__file__).parents[1] / "docs/agent-quickstart.md").read_text(encoding="utf-8")
    assert json.loads(guide.split("```json\n", 1)[1].split("```", 1)[0]) == RECIPE


def _ok(http, headers, tool, **args):
    failed, result = _call(http, tool, args, headers=headers)
    assert not failed, result
    assert headers["Authorization"].removeprefix("Bearer ") not in json.dumps(result)
    return result


def test_two_clean_workspaces_reproduce_with_independent_grants_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plane = _client(controller_enabled=False)
    first_id = None
    for user, project in (("alice", "r"), ("bob", "s")):
        home = tmp_path / user
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.chdir(home)
        assert not list(home.iterdir())
        # Fixture provisioning only: grant each project exactly its own synthetic reference.
        ref = f"gcp-secret://smoke-{project}/dataset"
        policy = plane.put(
            f"/api/v1/policies/acme/{project}",
            headers={**ADMIN, "Idempotency-Key": f"policy-{project}"},
            json={"allowed_secret_references": [ref]},
        )
        assert policy.is_success, policy.text
        headers = _bearer(plane, user, project=project)
        http = TestClient(plane.app, base_url=ORIGIN)
        session, _ = _session(home, http, ClientIdentity(token=headers["Authorization"].removeprefix("Bearer ")))
        session.project_id = project
        doctor = CliRunner().invoke(mcp, ["doctor", "--json"], obj=session)
        assert doctor.exit_code == 0 and "eyv_" not in doctor.output, doctor.output
        scope = {"org_id": "acme", "project_id": project}
        assert json.loads(doctor.output)["scope"] == scope
        context = _ok(http, headers, "get_context")
        assert context["actor"]["subject"] == user and context["scope"] == scope
        assert {"read", "submit", "operate"} <= set(context["permissions"])
        draft = _ok(http, headers, "draft_workload", **RECIPE)
        assert draft["drafted"] and not draft["submitted"]
        spec = draft["draft"]["spec"]
        assert spec["execution"]["command"] == RECIPE["command"] and not spec.get("secret_mounts")
        if first_id:
            failed, denied = _call(http, "get_workload", {"workload_id": first_id}, headers=headers)
            assert failed and denied["status"] == 403 and "smoke-r" not in str(denied)
            foreign = spec | {"secret_mounts": {"DATA_TOKEN": "gcp-secret://smoke-r/dataset"}}
            failed, denied = _call(http, "preflight_workload", {"spec": foreign}, headers=headers)
            assert failed and denied["status"] == 403
        spec["secret_mounts"] = {"DATA_TOKEN": ref}
        assert not _ok(http, headers, "preflight_workload", spec=spec)["submitted"]
        assert _ok(http, headers, "list_workloads")["total"] == 0
        args = {"spec": spec, "idempotency_key": f"submit-{user}"}
        receipt = _ok(http, headers, "submit_workload", **args)
        wid = receipt["workload"]["id"]
        assert not receipt["replayed"] and receipt["workload"]["created_by"] == user and wid != first_id
        first_id = first_id or wid
        http.close()

        # No session cookies or client memory: use just this account and its saved receipt.
        fresh = TestClient(plane.app, base_url=ORIGIN)
        assert _ok(fresh, headers, "get_context")["scope"] == scope
        lookup = {"workload_id": wid, "section": "summary"}
        assert _ok(fresh, headers, "get_workload", **lookup)["state"] == "pending"
        replay = _ok(fresh, headers, "submit_workload", **args)
        assert replay["replayed"] and replay["workload"]["id"] == wid
        assert _ok(fresh, headers, "list_workloads")["total"] == 1
        cancel = {"workload_id": wid, "idempotency_key": f"cancel-{user}"}
        assert _ok(fresh, headers, "cancel_workload", **cancel)["cancel_requested"]
        assert _ok(fresh, headers, "get_workload", **lookup)["state"] == "cancelled"
        fresh.close()
