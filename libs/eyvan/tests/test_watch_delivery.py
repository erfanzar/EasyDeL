# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The relay never needs a connected client, a client token, or an audit payload."""

import asyncio
import ipaddress
import json
import logging
from datetime import timedelta

import httpx
import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _client
from test_mcp_server import _isolated_home as _isolated_home
from test_webhooks import SECRET, _patch_transport, _Plane
from test_workload_watches import BOB, SCOPE, _emit, _subscribe, _tool

from eyvan import records as rec
from eyvan.server.controller import webhook_delivery
from eyvan.server.controller._support import _system_principal
from eyvan.server.service import ControlPlaneService
from eyvan.server.service import webhooks as wh
from eyvan.server.service._control_plane import watches
from eyvan.server.service.errors import AuthorizationError
from eyvan.server.service.webhooks import SIGNATURE_HEADER, sign

URL = "https://93.184.216.34/notify"


def _register(http, **overrides):
    body = {**SCOPE, "url": URL, "secret": SECRET, "watch_subject": "alice", **overrides}
    return http.post("/api/v1/webhooks", json=body, headers=ADMIN)


def _setup(monkeypatch, *responses):
    http = _client()
    repo = http.app.state.service.repository

    async def provision():
        async with repo.transaction() as tx:
            await tx.put_user(rec.UserRecord(subject="alice", email="alice@example.org", created_by="root"))
            grant = rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **SCOPE)
            await tx.put_role_grant(rec.RoleGrantRecord(subject="alice", granted_by="root", grant=grant))

    asyncio.run(provision())
    wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
    registered = _register(http)
    assert registered.status_code == 201, registered.text
    dest = registered.json()["id"]
    watch = _subscribe(http, wid, destination_id=dest, event_types=["workload.progress_stalled"])
    plane = _Plane(repo, responses=responses, allow_private=False)
    plane.service = ControlPlaneService(repo)
    _patch_transport(monkeypatch, plane)
    _emit(http, wid, "workload.updated", "workload.progress_stalled")
    return http, plane, watch


def _tick(plane):
    return asyncio.run(plane.deliver_watch_alerts_once())


def _status(http):
    (watch,) = _tool(http, "list_watches", {})["watches"]
    return watch["delivery"]


def _update(plane, watch, **changes):
    async def edit():
        async with plane.repository.transaction() as tx:
            current = await tx.get_workload_watch(watch["watch_id"])
            await tx.put_workload_watch(current.model_copy(update=changes))

    asyncio.run(edit())


def test_approved_relay_is_personal_signed_and_not_a_project_subscription(monkeypatch):
    http, plane, watch = _setup(monkeypatch)
    assert asyncio.run(plane.deliver_webhooks_once()) == 0 and not plane.sent
    query = {"watch_id": watch["watch_id"]}
    (alert,) = _tool(http, "list_alerts", query)["alerts"]
    _tool(http, "acknowledge_alert", {"alert_id": alert["alert_id"]})
    assert _tick(plane) == 1
    assert _tick(plane) == 0
    ((url, content, headers),) = plane.sent
    assert url == URL and headers[SIGNATURE_HEADER] == sign(SECRET, content)
    assert b"never-include-this" not in content and b"acknowledged" not in content and b"alice" not in content
    (item,) = json.loads(content)["alerts"]
    assert item["alert_id"] == alert["alert_id"]
    status = _status(http)
    assert status["delivered_sequence"] == alert["sequence"] and status["status"] == "ready"
    listing = http.get("/api/v1/watches", params=SCOPE, headers=DEV_ALICE).json()
    assert listing == _tool(http, "list_watches", {})
    assert listing["destination_ids"] == ["inbox", watch["destination_id"]]
    assert URL not in str(listing) and SECRET not in str(listing)
    assert _tool(http, "list_watches", {}, BOB) == {"watches": [], "destination_ids": ["inbox"], "next_cursor": None}
    args = {"workload_id": watch["workload_id"], "idempotency_key": "bob", "destination_id": watch["destination_id"]}
    _tool(http, "watch_workload", args, BOB, 404)
    _tool(http, "set_watch_delivery", {**query, "action": "mute"}, BOB, 404)
    _tool(http, "watch_workload", {**args, "destination_id": URL}, error=400)
    assert _register(http, url="http://93.184.216.34/").status_code == 400
    assert _register(http, actions=["workload.started"]).status_code == 400
    ordinary = _register(http, watch_subject=None).json()["id"]
    _tool(http, "watch_workload", {**args, "destination_id": ordinary}, error=404)


def test_relay_failure_mute_dead_letter_and_manual_retry_survive_restart(monkeypatch):
    http, plane, watch = _setup(monkeypatch, *[httpx.ConnectError("private receiver data") for _ in range(5)])
    query = {"watch_id": watch["watch_id"]}
    assert _tick(plane) == 0
    first = _status(http)
    assert first["status"] == "retrying" and first["attempts"] == 1 and "private" not in str(first)
    assert _tick(plane) == 0 and len(plane.sent) == 1
    plane.service = ControlPlaneService(plane.repository)
    mute = http.post(
        f"/api/v1/watches/{watch['watch_id']}/delivery", json={**SCOPE, "action": "mute"}, headers=DEV_ALICE
    )
    assert mute.status_code == 200 and mute.json()["delivery"]["status"] == "muted"
    assert _tick(plane) == 0 and len(plane.sent) == 1
    _tool(http, "set_watch_delivery", {**query, "action": "unmute"})
    for _ in range(4):
        _update(plane, watch, delivery_due_at=rec.utcnow())
        assert _tick(plane) == 0
    assert _status(http)["status"] == "dead_letter" and len(plane.sent) == 5
    assert _tick(plane) == 0 and len(plane.sent) == 5
    _tool(http, "set_watch_delivery", {**query, "action": "retry"})
    assert _tick(plane) == 1
    assert len({content for _, content, _ in plane.sent}) == 1
    assert not _tool(http, "list_alerts", query)["alerts"][0]["acknowledged"]
    assert _status(http)["attempts"] == 0 and _status(http)["last_error"] is None


@pytest.mark.parametrize("phase", ["dns", "send"])
@pytest.mark.parametrize("limit", ["network", "watch"])
def test_relay_deadline_counts_hung_attempts(monkeypatch, phase, limit):
    http, plane, watch = _setup(monkeypatch)
    assert 0 < webhook_delivery._DELIVERY_TIMEOUT_S < 60
    if limit == "network":
        monkeypatch.setattr(webhook_delivery, "_DELIVERY_TIMEOUT_S", 0.1)
    else:
        now = rec.utcnow() + timedelta(seconds=30)
        monkeypatch.setattr(watches.s, "utcnow", lambda: now)
        monkeypatch.setattr(webhook_delivery, "utcnow", lambda: now)
        _update(plane, watch, expires_at=now + timedelta(seconds=0.1 if phase == "dns" else 5.1))

        def resolve(url):
            nonlocal now
            now += timedelta(seconds=5)
            return []

        monkeypatch.setattr(wh, "resolve_target_addresses", resolve)
    started = False

    async def hang(*args, **kwargs):
        nonlocal started
        started = True
        await asyncio.Event().wait()

    async def tick():
        with monkeypatch.context() as patch:
            if phase == "dns":
                patch.setattr(asyncio, "to_thread", hang)
            else:
                patch.setattr(plane, "_post", hang)
            async with asyncio.timeout(2):
                return await plane.deliver_watch_alerts_once()

    assert asyncio.run(tick()) == 0 and started
    status = _status(http)
    assert status["status"] == "retrying" and status["attempts"] == 1 and status["delivered_sequence"] == 0


def test_unexpected_relay_error_is_counted_without_logging_receiver(monkeypatch, caplog):
    http, plane, _ = _setup(monkeypatch, RuntimeError(f"private text {URL}?key={SECRET}"))
    assert _tick(plane) == 0
    status = _status(http)
    assert status["status"] == "retrying" and status["attempts"] == 1
    for marker in ("private text", "/notify", SECRET):
        assert marker not in caplog.text and marker not in str(status)


def test_relay_cancellation_does_not_finish_the_claim(monkeypatch):
    http, plane, _ = _setup(monkeypatch)

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(plane, "_post", cancelled)
    with pytest.raises(asyncio.CancelledError):
        _tick(plane)
    assert _status(http)["status"] == "sending" and _tick(plane) == 0


@pytest.mark.parametrize("code", [204, 307, 503])
def test_transport_closes_response_without_reading_or_logging_target(monkeypatch, caplog, code):
    with monkeypatch.context() as setup_patch:
        http, plane, watch = _setup(setup_patch)
    host = "xn--bcher-kva.example"
    url = "https://bücher.example:9443/private-path?key=private-query"

    async def change_url():
        async with plane.repository.transaction() as tx:
            receiver = await tx.get_webhook(watch["destination_id"])
            await tx.put_webhook(receiver.model_copy(update={"url": url}))

    asyncio.run(change_url())
    names = []

    def resolve(name):
        names.append(name)
        return [ipaddress.ip_address("93.184.216.34")]

    class Body(httpx.AsyncByteStream):
        read = closed = False

        async def __aiter__(self):
            self.read = True
            yield b"untrusted body"

        async def aclose(self):
            self.closed = True

    body = Body()
    requests = []

    async def handle(self, request):
        requests.append(request)
        logging.getLogger("httpcore.http11").debug("Location: %s", url)
        return httpx.Response(code, stream=body, headers={"Location": url.encode("utf-8")})

    monkeypatch.setattr(wh, "_resolved_addresses", resolve)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    with caplog.at_level(logging.DEBUG):
        assert _tick(plane) == int(code == 204)
        logging.getLogger("httpx").info("unrelated request")
    assert "unrelated request" in caplog.text
    assert names == [host]
    (request,) = requests
    assert str(request.url) == "https://93.184.216.34:9443/private-path?key=private-query"
    assert request.headers["Host"] == f"{host}:9443" and request.extensions["sni_hostname"] == host
    assert body.closed and not body.read
    assert _status(http)["attempts"] == int(code != 204)
    for marker in (host, "93.184.216.34", "private-path", "private-query"):
        assert marker not in caplog.text


@pytest.mark.parametrize("reason", ["revoked", "disabled", "deleted", "gap", "expired", "stopped"])
def test_relay_rechecks_current_authority_and_history_before_sending(monkeypatch, reason):
    http, plane, watch = _setup(monkeypatch)

    async def change():
        async with plane.repository.transaction() as tx:
            if reason == "revoked":
                (grant,) = await tx.list_role_grants(subject="alice")
                await tx.delete_role_grant(grant.key)
            elif reason == "disabled":
                user = await tx.get_user("alice")
                await tx.put_user(user.model_copy(update={"disabled": True}))
            elif reason == "deleted":
                await tx.delete_webhook(watch["destination_id"])
            elif reason == "gap":
                await tx.prune_events(before=rec.utcnow() + timedelta(days=1))

    asyncio.run(change())
    if reason == "expired":
        _update(plane, watch, expires_at=rec.utcnow())
    elif reason == "stopped":
        _tool(http, "unwatch_workload", {"watch_id": watch["watch_id"]})
    assert _tick(plane) == 0 and not plane.sent
    if reason not in {"expired", "stopped"}:
        assert _status(http)["status"] == "dead_letter"


@pytest.mark.parametrize("expires_during_scan", [True, False])
def test_slow_scan_checks_watch_expiry_and_starts_a_fresh_claim(monkeypatch, expires_during_scan):
    _, plane, watch = _setup(monkeypatch)
    now = rec.utcnow()
    if expires_during_scan:
        _update(plane, watch, expires_at=now + timedelta(seconds=60))
    monkeypatch.setattr(watches.s, "utcnow", lambda: now)
    scan = watches._scan

    async def slow_scan(*args, **kwargs):
        nonlocal now
        result = await scan(*args, **kwargs)
        now += timedelta(seconds=60)
        return result

    monkeypatch.setattr(watches, "_scan", slow_scan)
    admin = _system_principal()
    claim = asyncio.run(plane.service.claim_watch_delivery(admin, watch["watch_id"]))
    if expires_during_scan:
        assert claim is None
    else:
        assert claim is not None
        assert asyncio.run(plane.service.finish_watch_delivery(admin, claim, success=True))


def _split_grants(plane, now, read_seconds, submit_seconds):
    async def replace():
        async with plane.repository.transaction() as tx:
            (operator,) = await tx.list_role_grants(subject="alice")
            for role, project, seconds in (
                (rec.Role.PROJECT_OPERATOR, SCOPE["project_id"], 1),
                (rec.Role.PROJECT_VIEWER, SCOPE["project_id"], read_seconds),
                (rec.Role.PROJECT_SUBMITTER, SCOPE["project_id"], submit_seconds),
                (rec.Role.PROJECT_OPERATOR, "other", 2),
                (rec.Role.PROJECT_ADMIN, "other", None),
            ):
                grant = rec.RoleGrant(role=role, org_id=SCOPE["org_id"], project_id=project)
                expiry = None if seconds is None else now + timedelta(seconds=seconds)
                await tx.put_role_grant(operator.model_copy(update={"grant": grant, "expires_at": expiry}))

    asyncio.run(replace())


@pytest.mark.parametrize("read_seconds,submit_seconds", [(3, 5), (5, 3)])
@pytest.mark.parametrize("matching", [True, False])
def test_grant_expiry_during_scan_preserves_cursor(monkeypatch, read_seconds, submit_seconds, matching):
    http, plane, watch = _setup(monkeypatch)
    now = rec.utcnow()
    _split_grants(plane, now, read_seconds, submit_seconds)
    monkeypatch.setattr(watches.s, "utcnow", lambda: now)
    scan = watches._scan

    async def slow_scan(*args, **kwargs):
        nonlocal now
        alerts, anchor, more = await scan(*args, **kwargs)
        assert alerts
        now += timedelta(seconds=3)
        return alerts if matching else [], anchor, more

    monkeypatch.setattr(watches, "_scan", slow_scan)
    assert asyncio.run(plane.service.claim_watch_delivery(_system_principal(), watch["watch_id"])) is None

    async def check_cursor():
        async with plane.repository.transaction() as tx:
            current = await tx.get_workload_watch(watch["watch_id"])
            assert current.delivery_cursor is None and current.delivery_claim is None

    asyncio.run(check_cursor())
    assert _status(http)["status"] == "dead_letter"


@pytest.mark.parametrize("phase", ["commit", "dns"])
@pytest.mark.parametrize("grants", [None, (3, 5), (5, 3)])
def test_expiry_after_claim_prevents_post(monkeypatch, phase, grants):
    _, plane, watch = _setup(monkeypatch)
    now = rec.utcnow()
    if grants:
        _split_grants(plane, now, *grants)
    monkeypatch.setattr(watches.s, "utcnow", lambda: now)
    monkeypatch.setattr(webhook_delivery, "utcnow", lambda: now)
    claim = plane.service.claim_watch_delivery
    steps = []

    async def delayed_claim(*args):
        nonlocal now
        result = await claim(*args)
        if result is not None:
            steps.append((result.expires_at - now).total_seconds())
        if phase == "commit":
            now += timedelta(seconds=3 if grants else 60)
        return result

    def resolve(url):
        nonlocal now
        steps.append("dns")
        now += timedelta(seconds=3 if grants else 1)
        return []

    if phase == "dns" and not grants:
        _update(plane, watch, expires_at=now + timedelta(seconds=1))
    monkeypatch.setattr(plane.service, "claim_watch_delivery", delayed_claim)
    monkeypatch.setattr(wh, "resolve_target_addresses", resolve)
    assert _tick(plane) == 0
    assert not plane.sent
    deadline = 3 if grants else (60 if phase == "commit" else 1)
    assert steps == ([deadline] if phase == "commit" else [deadline, "dns"])


def test_personal_watch_pagination_binds_owner_scope_and_workload():
    http = _client()
    wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
    ids = {_subscribe(http, wid, idempotency_key=str(i))["watch_id"] for i in range(3)}
    args = {"workload_id": wid, "limit": 2}
    first = _tool(http, "list_watches", args)
    cursor = first["next_cursor"]
    assert cursor and len(first["watches"]) == 2
    page = _tool(http, "list_watches", {**args, "cursor": cursor})
    assert not page["next_cursor"] and {w["watch_id"] for w in first["watches"] + page["watches"]} == ids
    _tool(http, "list_watches", {**args, "cursor": cursor}, BOB, 400)
    _tool(http, "list_watches", {"cursor": cursor}, error=400)
    _tool(http, "set_watch_delivery", {"watch_id": next(iter(ids)), "action": "mute"}, error=409)


def test_stale_delivery_cannot_advance_a_new_claim_or_restart_a_stopped_watch(monkeypatch):
    http, plane, watch = _setup(monkeypatch)
    wid = watch["watch_id"]
    admin = _system_principal()
    svc = plane.service
    with pytest.raises(AuthorizationError):
        asyncio.run(svc.claim_watch_delivery(rec.Principal(subject="alice"), wid))
    first = asyncio.run(svc.claim_watch_delivery(admin, wid))
    assert first and _status(http)["status"] == "sending"
    assert _tick(plane) == 0 and not plane.sent
    _update(plane, watch, delivery_due_at=rec.utcnow())
    second = asyncio.run(svc.claim_watch_delivery(admin, wid))
    assert second and second.claim_id != first.claim_id and second.alerts == first.alerts
    assert not asyncio.run(svc.finish_watch_delivery(admin, first, success=True))
    assert _status(http)["delivered_sequence"] == 0
    _tool(http, "unwatch_workload", {"watch_id": wid})
    assert not asyncio.run(svc.finish_watch_delivery(admin, second, success=True))
    assert not _tool(http, "list_watches", {})["watches"]


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("action", ["mute", "stop"])
def test_pausing_a_claim_charges_only_expired_attempts_once(monkeypatch, expired, action):
    http, plane, watch = _setup(monkeypatch)
    query = {"watch_id": watch["watch_id"]}
    admin = _system_principal()
    claim = asyncio.run(plane.service.claim_watch_delivery(admin, watch["watch_id"]))
    assert claim is not None
    if expired:
        _update(plane, watch, delivery_due_at=rec.utcnow())
    tool = "unwatch_workload" if action == "stop" else "set_watch_delivery"
    args = query if action == "stop" else {**query, "action": action}
    result = _tool(http, tool, args)
    delivery = result["delivery"]
    assert delivery["status"] == ("stopped" if action == "stop" else "muted")
    assert delivery["attempts"] == int(expired) and bool(delivery["last_error"]) == expired
    assert _tool(http, tool, args)["delivery"] == delivery
    assert not asyncio.run(plane.service.finish_watch_delivery(admin, claim, success=True))
    if action == "mute":
        _tool(http, tool, {**query, "action": "retry"}, error=409)
        _tool(http, tool, {**query, "action": "unmute"})
        assert _status(http)["attempts"] == int(expired)
        assert _tick(plane) == 1


@pytest.mark.parametrize("mute_before_tick", [False, True])
def test_abandoned_claims_exhaust_retry_budget_and_stale_completion_cannot_undo_rearm(monkeypatch, mute_before_tick):
    http, plane, watch = _setup(monkeypatch)
    admin = _system_principal()
    wid = watch["watch_id"]
    for _ in range(5):
        claim = asyncio.run(plane.service.claim_watch_delivery(admin, wid))
        assert claim is not None
        _update(plane, watch, delivery_due_at=rec.utcnow())
        assert not asyncio.run(plane.service.finish_watch_delivery(admin, claim, success=True))
    plane.service = ControlPlaneService(plane.repository)
    if mute_before_tick:
        paused = _tool(http, "set_watch_delivery", {"watch_id": wid, "action": "mute"})
        assert paused["delivery"]["status"] == "dead_letter"
        assert _tool(http, "set_watch_delivery", {"watch_id": wid, "action": "unmute"})["replayed"]
    assert _tick(plane) == 0 and not plane.sent
    status = _status(http)
    assert status["attempts"] == 5 and status["status"] == "dead_letter" and status["next_attempt_at"] is None
    assert status["last_error"] and status["delivered_sequence"] == 0
    _tool(http, "set_watch_delivery", {"watch_id": wid, "action": "retry"})
    assert not asyncio.run(plane.service.finish_watch_delivery(admin, claim, success=False))
    assert _status(http)["attempts"] == 0 and _status(http)["status"] == "ready"
    assert _tick(plane) == 1 and json.loads(plane.sent[0][1])["alerts"] == claim.alerts
