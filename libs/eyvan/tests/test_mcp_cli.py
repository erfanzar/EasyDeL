# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan mcp config`` / ``install``: redacted entries, owner-only merge, no token on screen.

The CLI talks to a real in-process plane through a thin adapter, so ``install``
mints a real personal token and the written entry is proven to authenticate.
"""

from __future__ import annotations

import json
import stat
import typing as tp

import click
import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from eyvan.config import EyvanSettings
from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.commands.http import EyvanApiError
from eyvan.sdk.commands.mcp import mcp, needs_private_network
from eyvan.sdk.commands.state import CliSession, ContextOverrides
from eyvan.sdk.contexts import FileContextStore
from eyvan.server.api.app import create_app

ORIGIN = "http://127.0.0.1:8080"
ADMIN = {"X-Eyvan-User": "root", "X-Eyvan-Roles": "fleet_admin"}
PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


class _AppClient:
    """The CLI's ApiClient protocol, answered by an in-process plane."""

    def __init__(self, http: TestClient, headers: dict[str, str]) -> None:
        self.http = http
        self.headers = headers
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, path: str, *, params=None, json=None, headers=None) -> tp.Any:
        self.calls.append((method, path))
        response = self.http.request(method, path, params=params, json=json, headers={**self.headers, **(headers or {})})
        if response.status_code >= 400:
            raise click.ClickException(f"{response.status_code}: {response.text[:200]}")
        return response.json()


def _plane(*, team_mode: bool) -> TestClient:
    settings = EyvanSettings(dev_auth_enabled=True, team_mode=team_mode, artifact_token_key="k" * 32)
    return TestClient(create_app(settings=settings), base_url=ORIGIN)


def _login_token(http: TestClient) -> str:
    created = http.post(
        "/api/v1/team/invites",
        json={
            "email": "alice@example.com",
            "subject": "alice",
            "role": "project_operator",
            "org_id": "acme",
            "project_id": "r",
        },
        headers=ADMIN,
    )
    assert created.status_code == 201, created.text
    http.post("/api/v1/team/invites/accept", json={"token": created.json()["token"], "password": PASSWORD})
    http.cookies.clear()
    login = http.post(
        "/api/v1/team/login", json={"email": "alice@example.com", "password": PASSWORD, "token_name": "cli-test"}
    )
    assert login.status_code == 200, login.text
    return str(login.json()["token"])


def _session(tmp_path, http: TestClient, identity: ClientIdentity) -> tuple[CliSession, _AppClient]:
    client = _AppClient(http, identity.headers())
    store = FileContextStore(tmp_path / "contexts.json")
    session = CliSession(
        client=client,  # type: ignore[arg-type]
        identity=identity,
        context_store=store,
        context_config=store.load(),
        base_url=ORIGIN,
        org_id="acme",
        project_id="r",
        overrides=ContextOverrides(),
    )
    return session, client


def _team(tmp_path) -> tuple[TestClient, str, CliSession, _AppClient]:
    http = _plane(team_mode=True)
    token = _login_token(http)
    session, client = _session(tmp_path, http, ClientIdentity(token=token))
    return http, token, session, client


@pytest.fixture
def probe(tmp_path, monkeypatch):
    identity = ClientIdentity(token="eyv_test_only")
    session, client = _session(tmp_path, _plane(team_mode=False), identity)
    calls = []
    replies = [
        {"protocolVersion": "2025-06-18", "instructions": "eyv_test_only"},
        {"tools": [{"name": "get_context"}, {"name": "eyv_test_only"}]},
        {"content": [{"type": "text", "text": '{"scope":{"org_id":"acme","project_id":"r"},"secret":"eyv_test_only"}'}]},
    ]

    def request(method, path, *, json, headers):
        calls.append((method, path, json, headers.copy()))
        result = replies[len(calls) - 1]
        if isinstance(result, Exception):
            raise result
        return {"jsonrpc": "2.0", "id": json["id"], "result": result}

    monkeypatch.setattr(client, "request", request)
    return session, calls, replies


@pytest.mark.parametrize("args", [["doctor", "--json"], ["install", "--xerxes"], ["config"]])
@pytest.mark.parametrize("host", ["plane.example.test", "10.0.0.1", "localhost.example.test", "[fd00::1]"])
def test_mcp_rejects_remote_http_before_sending_identity(probe, host, args) -> None:
    session, calls, _ = probe
    session.base_url = f"http://{host}:8080"
    result = CliRunner().invoke(mcp, args, obj=session)
    assert calls == []
    assert result.exit_code == 1 and "HTTPS" in result.output and "eyv_test_only" not in result.output


@pytest.mark.parametrize("host", ["127.1.2.3", "localhost", "[::1]"])
def test_mcp_allows_loopback_http(probe, host) -> None:
    session, calls, _ = probe
    session.base_url = f"http://{host}:8080"
    result = CliRunner().invoke(mcp, ["doctor"], obj=session)
    assert result.exit_code == 0 and len(calls) == 3


def test_mcp_root_refuses_remote_http_before_client_setup(monkeypatch) -> None:
    from eyvan.sdk import cli

    def unexpected_client(*args, **kwargs):
        pytest.fail("must refuse remote HTTP before preparing authenticated transport")

    monkeypatch.setattr(cli, "EyvanClient", unexpected_client)
    result = CliRunner().invoke(cli.main, ["--url", "http://remote.test", "--token", "synthetic", "mcp", "doctor"])
    assert result.exit_code == 1 and "HTTPS" in result.output and "synthetic" not in result.output


def test_mcp_https_install_mentions_agent_trust(tmp_path) -> None:
    session, _ = _session(tmp_path, _plane(team_mode=False), ClientIdentity(dev_user="alice"))
    session.base_url = "https://plane.example.test"
    result = CliRunner().invoke(mcp, ["install", "--xerxes", "--json"], obj=session)
    assert result.exit_code == 0, result.output
    assert any("CA" in note and "agent" in note for note in json.loads(result.output)["notes"])


@pytest.mark.parametrize("team", [False, True])
def test_doctor_uses_existing_identity_against_in_process_plane(tmp_path, team) -> None:
    if team:
        _, _, session, client = _team(tmp_path)
    else:
        session, client = _session(tmp_path, _plane(team_mode=False), ClientIdentity(dev_user="alice"))
    result = CliRunner().invoke(mcp, ["doctor"], obj=session)
    assert result.exit_code == 0, result.output
    assert "acme/r" in result.output and "eyv_" not in result.output
    assert client.calls == [("POST", "/api/v1/mcp")] * 3


def test_doctor_only_probes_mcp_and_never_prints_untrusted_fields(probe, tmp_path) -> None:
    session, calls, _ = probe
    session.base_url = "https://example.test/eyv_test_only"
    before = set(tmp_path.rglob("*"))
    result = CliRunner().invoke(mcp, ["doctor", "--json"], obj=session)
    assert result.exit_code == 0, result.output
    assert "eyv_test_only" not in result.output
    report = json.loads(result.output)
    assert report["ok"] and report["tool_count"] == 2 and report["protocol_version"] == "2025-06-18"
    assert report["scope"] == {"org_id": "acme", "project_id": "r"}
    assert [body["method"] for _, _, body, _ in calls] == ["initialize", "tools/list", "tools/call"]
    assert calls[-1][2]["params"] == {"name": "get_context", "arguments": {}}
    assert "MCP-Protocol-Version" not in calls[0][3]
    assert all(call[3]["MCP-Protocol-Version"] == "2025-06-18" for call in calls[1:])
    for method, path, body, headers in calls:
        assert (method, path) == ("POST", "/api/v1/mcp") and body["jsonrpc"] == "2.0"
        assert headers["X-Eyvan-Org"] == "acme" and headers["X-Eyvan-Project"] == "r"
        assert "Authorization" not in headers  # the session transport already carries identity
    assert set(tmp_path.rglob("*")) == before


def test_doctor_without_a_unique_scope_recommends_explicit_scope(probe) -> None:
    session, _, replies = probe
    session.org_id = session.project_id = None
    replies[2] = {"content": [{"type": "text", "text": '{"scope":null}'}]}
    result = CliRunner().invoke(mcp, ["doctor"], obj=session)
    assert result.exit_code == 0, result.output
    assert "--org" in result.output and "--project" in result.output
    assert "get_context" in result.output and "eyvan tokens revoke" in result.output
    assert "expir" in result.output and "eyv_test_only" not in result.output


@pytest.mark.parametrize(
    ("stage", "reply", "hint"),
    [
        (0, EyvanApiError(401, "Bearer eyv_test_only"), "eyvan login"),
        (0, click.ClickException("https://user:eyv_test_only@example.test"), "--url"),
        (0, {"protocolVersion": "eyv_test_only"}, "initialize"),
        (1, {"tools": [{"name": "eyv_test_only"}]}, "get_context"),
        (2, {"isError": True, "content": [{"type": "text", "text": "eyv_test_only"}]}, "get_context"),
        (2, {"content": [{"type": "text", "text": "eyv_test_only"}]}, "get_context"),
        (2, {"content": [{"type": "text", "text": "{}"}]}, "get_context"),
        (2, {"structuredContent": {"scope": {"org_id": "eyv_test_only", "project_id": "r"}}}, "get_context"),
    ],
)
def test_doctor_stops_on_failure_and_hides_credentials(probe, stage, reply, hint) -> None:
    session, calls, replies = probe
    replies[stage] = reply
    result = CliRunner().invoke(mcp, ["doctor", "--json"], obj=session)
    assert result.exit_code == 1 and len(calls) == stage + 1
    assert "eyv_test_only" not in result.output
    report = json.loads(result.output)
    assert not report["ok"] and hint in report["error"]


def test_doctor_reports_rpc_failure_without_server_detail(probe, monkeypatch) -> None:
    session, _, _ = probe

    def failed(*args, **kwargs):
        return {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "eyv_test_only"}}

    monkeypatch.setattr(session.client, "request", failed)
    result = CliRunner().invoke(mcp, ["doctor"], obj=session)
    assert result.exit_code == 1 and "initialize" in result.output and "eyv_test_only" not in result.output


def test_config_prints_the_entry_with_the_token_redacted(tmp_path) -> None:
    _http, token, session, _client = _team(tmp_path)
    result = CliRunner().invoke(mcp, ["config", "--json"], obj=session)
    assert result.exit_code == 0, result.output
    assert token not in result.output
    document = json.loads(result.output)
    assert document == {
        "eyvan": {
            "transport": "streamable_http",
            "url": f"{ORIGIN}/api/v1/mcp",
            "headers": {"Authorization": "Bearer <redacted>", "X-Eyvan-Org": "acme", "X-Eyvan-Project": "r"},
            "allowPrivateNetwork": True,
        }
    }
    named = CliRunner().invoke(mcp, ["config", "--name", "plane"], obj=session)
    assert named.exit_code == 0 and token not in named.output and '"plane"' in named.output


def test_install_writes_owner_only_merges_and_never_prints_the_token(tmp_path) -> None:
    http, login_token, session, client = _team(tmp_path)
    path = tmp_path / "xerxes" / "mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"other": {"command": "other-server", "args": ["--x"]}}), encoding="utf-8")

    result = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path)], obj=session)
    assert result.exit_code == 0, result.output
    assert login_token not in result.output and "eyv_" not in result.output
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["other"] == {"command": "other-server", "args": ["--x"]}
    entry = document["eyvan"]
    assert entry["transport"] == "streamable_http" and entry["url"] == f"{ORIGIN}/api/v1/mcp"
    assert entry["allowPrivateNetwork"] is True
    minted = entry["headers"]["Authorization"].removeprefix("Bearer ")
    assert minted.startswith("eyv_") and minted != login_token  # a fresh, separate token
    assert minted not in result.output
    assert ("POST", "/api/v1/team/tokens") in client.calls

    # The written entry authenticates as alice, and the token is listed as revocable.
    reply = http.post(
        "/api/v1/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers=entry["headers"],
    )
    assert reply.status_code == 200 and reply.json()["result"]["tools"]
    names = [
        item["name"]
        for item in http.get("/api/v1/team/tokens", headers={"Authorization": f"Bearer {minted}"}).json()["tokens"]
    ]
    assert any(name.startswith("agent-xerxes-") for name in names)

    # A second install refuses to overwrite and changes nothing.
    before = path.read_bytes()
    refused = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path)], obj=session)
    assert refused.exit_code != 0 and "--yes" in refused.output
    assert path.read_bytes() == before
    replaced = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path), "--yes", "--json"], obj=session)
    assert replaced.exit_code == 0, replaced.output
    assert "eyv_" not in replaced.output
    again = json.loads(path.read_text(encoding="utf-8"))
    assert (
        set(again) == {"other", "eyvan"}
        and again["eyvan"]["headers"]["Authorization"] != entry["headers"]["Authorization"]
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_install_preserves_the_list_shape(tmp_path) -> None:
    _http, _token, session, _client = _team(tmp_path)
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps([{"name": "a", "command": "a"}]), encoding="utf-8")
    result = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path), "--name", "plane"], obj=session)
    assert result.exit_code == 0, result.output
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [item["name"] for item in document] == ["a", "plane"]
    assert document[1]["transport"] == "streamable_http"


def test_install_refuses_invalid_json_without_touching_it(tmp_path) -> None:
    _http, _token, session, client = _team(tmp_path)
    path = tmp_path / "mcp.json"
    path.write_text('{"secret": "sk-do-not-echo", ', encoding="utf-8")
    result = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path)], obj=session)
    assert result.exit_code != 0 and "not valid JSON" in result.output
    assert "sk-do-not-echo" not in result.output
    assert path.read_text(encoding="utf-8") == '{"secret": "sk-do-not-echo", '
    assert ("POST", "/api/v1/team/tokens") not in client.calls  # no token minted for nothing


def test_dev_auth_plane_needs_no_token(tmp_path) -> None:
    http = _plane(team_mode=False)
    identity = ClientIdentity(dev_user="alice", dev_roles=("project_operator",), dev_org="acme", dev_project="r")
    session, client = _session(tmp_path, http, identity)
    config = CliRunner().invoke(mcp, ["config"], obj=session)
    assert config.exit_code == 0, config.output
    assert "no team token is needed" in config.output and "Authorization" not in config.output

    path = tmp_path / "mcp.json"
    result = CliRunner().invoke(mcp, ["install", "--xerxes", "--path", str(path)], obj=session)
    assert result.exit_code == 0, result.output
    assert "no team token is needed and none was minted" in result.output
    assert ("POST", "/api/v1/team/tokens") not in client.calls
    entry = json.loads(path.read_text(encoding="utf-8"))["eyvan"]
    assert "Authorization" not in entry["headers"] and entry["headers"]["X-Eyvan-User"] == "alice"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    reply = http.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers=entry["headers"])
    assert reply.status_code == 200


def test_install_requires_the_xerxes_target(tmp_path) -> None:
    _http, _token, session, _client = _team(tmp_path)
    result = CliRunner().invoke(mcp, ["install", "--path", str(tmp_path / "x.json")], obj=session)
    assert result.exit_code == 2 and "--xerxes" in result.output


def test_private_network_classification_matches_xerxes() -> None:
    assert needs_private_network("http://127.0.0.1:8080/api/v1/mcp")
    assert needs_private_network("http://localhost:8080/api/v1/mcp")
    assert needs_private_network("http://10.1.2.3/api/v1/mcp")
    assert needs_private_network("http://[::1]:8080/api/v1/mcp")
    assert not needs_private_network("https://plane.example.com/api/v1/mcp")
    assert not needs_private_network("https://8.8.8.8/api/v1/mcp")


def test_the_group_is_registered_on_the_cli_root() -> None:
    from eyvan.sdk.cli import main

    group = main.commands["mcp"]
    assert isinstance(group, click.Group) and {"config", "install", "doctor"} <= set(group.commands)
