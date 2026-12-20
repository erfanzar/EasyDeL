# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Interactive authority comes from a verified dashboard session, not a credential's transport alone."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException, Request

from eyvan.config import EyvanSettings
from eyvan.identity.team_secrets import TEAM_SESSION_COOKIE
from eyvan.records import Principal, Role, RoleGrant
from eyvan.server.api import auth
from eyvan.server.api.dashboard_sessions import SESSION_COOKIE, DashboardSessionStore
from eyvan.server.api.inference_routes import _management_principal
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.control_plane import ControlPlaneService

ORIGIN = "https://dashboard.example.com"
ADMIN = Principal(subject="root", grants=(RoleGrant(role=Role.FLEET_ADMIN),))
DURABLE = RoleGrant(role=Role.PROJECT_SUBMITTER, org_id="acme", project_id="research")
CLAIM = RoleGrant(role=Role.PROJECT_VIEWER, org_id="acme", project_id="research")


class _Verifier:
    async def verify(self, token: str) -> Principal:
        if token == "bootstrap-subject":
            return auth.bootstrap_principal()
        if token != "verified":
            raise ValueError("provider rejected token")
        return Principal(subject="alice", grants=(CLAIM,))


@pytest.fixture
def app() -> FastAPI:
    app = FastAPI()
    service = ControlPlaneService(InMemoryRepository())
    app.state.service = service
    app.state.grant_resolver = service.active_grants_for
    app.state.dashboard_sessions = DashboardSessionStore(session_ttl_s=60, transaction_ttl_s=10)
    app.state.authenticator = auth.RequestAuthenticator(
        EyvanSettings(public_url=ORIGIN, team_mode=True, dev_auth_enabled=True, bootstrap_token="bootstrap"),
        verifier=_Verifier(),
        dashboard_sessions=app.state.dashboard_sessions,
    )
    return app


async def _team_session(app: FastAPI, ttl: int = 60) -> str:
    service: ControlPlaneService = app.state.service
    _, invite = await service.invite_user(ADMIN, email="alice@example.com", subject="alice", grants=(DURABLE,))
    _, _, session = await service.accept_invite(invite, password="correct horse battery", session_ttl_s=ttl)
    return session


def _oidc_session(app: FastAPI, token: str = "verified", ttl: int = 60) -> str:
    return app.state.dashboard_sessions.create_session(access_token=token, id_token=None, expires_in=ttl)


def _request(
    app: FastAPI,
    *,
    team: str = "",
    oidc: str = "",
    origins: tuple[str, ...] = (ORIGIN,),
    headers: tuple[tuple[str, str], ...] = (),
    method: str = "POST",
) -> Request:
    fields = [(b"origin", origin.encode()) for origin in origins]
    fields.extend((name.lower().encode(), value.encode()) for name, value in headers)
    cookies = [f"{name}={value}" for name, value in ((TEAM_SESSION_COOKIE, team), (SESSION_COOKIE, oidc)) if value]
    if cookies:
        fields.append((b"cookie", "; ".join(cookies).encode()))
    return Request({"type": "http", "app": app, "method": method, "scheme": "https", "path": "/", "headers": fields})


async def _refused(request: Request, status: int = 401) -> None:
    with pytest.raises(HTTPException) as exc:
        await auth.interactive_principal(request)
    assert exc.value.status_code == status


async def test_verified_sessions_use_the_normal_grant_union_and_credential_snapshot(app: FastAPI) -> None:
    team = _request(app, team=await _team_session(app))
    oidc = _request(app, oidc=_oidc_session(app))
    for request, claims in ((team, ()), (oidc, (CLAIM,))):
        principal = await auth.interactive_principal(request)
        assert principal.subject == "alice"
        assert principal.grants == (*claims, DURABLE)
        assert request.state.credential_grants == claims


async def test_team_api_token_is_not_a_session_even_when_named_dashboard_or_paired_with_oidc(app: FastAPI) -> None:
    session = await _team_session(app)
    _, api = await app.state.service.create_api_token(Principal(subject="alice"), name="dashboard")
    assert (await auth.authenticated_principal(_request(app, team=api))).subject == "alice"
    await _refused(_request(app, team=api, headers=(("X-Eyvan-Interactive", "true"),)))
    await _refused(_request(app, team=api, oidc=_oidc_session(app)))
    for token in (session, api):
        request = _request(app, team=session, headers=(("Authorization", f"Bearer {token}"),))
        assert (await auth.authenticated_principal(request)).subject == "alice"
        await _refused(request)


@pytest.mark.parametrize(
    "headers",
    [
        (("Authorization", "Bearer verified"),),
        (("Authorization", "Bearer bootstrap"),),
        (("X-Eyvan-User", "alice"), ("X-Eyvan-Roles", "fleet_admin")),
    ],
)
async def test_non_interactive_credentials_cannot_be_combined_with_cookies(app: FastAPI, headers) -> None:
    plain = _request(app, headers=headers)
    assert await auth.authenticated_principal(plain)
    await _refused(plain)
    await _refused(_request(app, headers=headers, oidc=_oidc_session(app)))


async def test_inference_management_keeps_standalone_dev_but_not_bearer_fallback(app: FastAPI) -> None:
    settings = EyvanSettings(dev_auth_enabled=True, bootstrap_token="bootstrap")
    app.state.authenticator = auth.RequestAuthenticator(settings)
    dev = _request(app, headers=(("X-Eyvan-User", "alice"), ("X-Eyvan-Roles", "fleet_admin")))
    assert (await _management_principal(dev)).subject == "alice"
    with pytest.raises(HTTPException, match="dashboard session"):
        await _management_principal(_request(app, headers=(("Authorization", "Bearer bootstrap"),)))


async def test_no_dev_fallback_or_header_smuggling(app: FastAPI) -> None:
    await _refused(_request(app))
    await _refused(_request(app, headers=(("Host", "localhost"), ("Sec-Fetch-Site", "same-origin"))))
    headers = (("Authorization", ""), ("Authorization", "Bearer verified"))
    await _refused(_request(app, oidc=_oidc_session(app), headers=headers))


async def test_team_session_must_still_be_active_and_owned_by_an_enabled_user(app: FastAPI) -> None:
    session = await _team_session(app)
    service: ControlPlaneService = app.state.service
    user = await service.get_team_user("alice")
    assert user is not None
    async with service.repository.transaction() as tx:
        await tx.put_user(user.model_copy(update={"disabled": True}))
    await _refused(_request(app, team=session))
    await _refused(_request(app, oidc=_oidc_session(app)))
    async with service.repository.transaction() as tx:
        await tx.put_user(user)
    await service.end_session(session)
    await _refused(_request(app, team=session, oidc=_oidc_session(app)))


async def test_expired_team_session(app: FastAPI) -> None:
    await _refused(_request(app, team=await _team_session(app, ttl=-1)))


async def test_oidc_session_must_be_live_and_reverified(app: FastAPI) -> None:
    dropped = _oidc_session(app)
    app.state.dashboard_sessions.drop(dropped)
    expired = _oidc_session(app, ttl=-1)
    for cookie in (dropped, expired, _oidc_session(app, "rejected"), _oidc_session(app, "bootstrap-subject")):
        await _refused(_request(app, oidc=cookie))


async def test_interactive_sessions_require_exactly_one_configured_origin(app: FastAPI) -> None:
    for cookies in ({"team": await _team_session(app)}, {"oidc": _oidc_session(app)}):
        for origins in ((), ("https://evil.example.com",), (ORIGIN, ORIGIN)):
            await _refused(_request(app, origins=origins, **cookies), 403)
        read = _request(app, method="GET", origins=(), **cookies)
        assert (await auth.authenticated_principal(read)).subject == "alice"
        await _refused(read, 403)
