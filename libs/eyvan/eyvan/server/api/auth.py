# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""HTTP identity adapters with dev headers and an injectable OIDC verifier."""

from __future__ import annotations

import asyncio
import functools
import getpass
import logging
import secrets
import typing as tp
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from eyvan._internal.json_types import JsonValue
from eyvan.config import EyvanSettings
from eyvan.identity.team_secrets import LOOPBACK_TEAM_SESSION_COOKIE, TEAM_SESSION_COOKIE, is_team_token
from eyvan.records import Principal, Role, RoleGrant
from eyvan.server.api._http import normalized_origin
from eyvan.server.api.dashboard_sessions import DASHBOARD_SESSION_EXPIRED, SESSION_COOKIE, DashboardSessionStore
from eyvan.server.local.auth import (
    LOCAL_DEVELOPMENT_CREDENTIAL_HEADER,
    LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL,
    LocalDevelopmentCredential,
)

if tp.TYPE_CHECKING:
    import jwt

_SAFE_METHODS: tp.Final = frozenset({"GET", "HEAD", "OPTIONS"})
_NON_SESSION_HEADERS: tp.Final = (
    "Authorization",
    "X-Eyvan-User",
    "X-Eyvan-Roles",
    "X-Eyvan-Org",
    "X-Eyvan-Project",
    LOCAL_DEVELOPMENT_CREDENTIAL_HEADER,
)
_LOOPBACK_HOSTS: tp.Final = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
DEFAULT_DEVELOPMENT_SCOPE: tp.Final = "default"
BOOTSTRAP_SUBJECT = "eyvan-bootstrap"
_DEV_ROLE_ALIASES: tp.Final[dict[str, Role]] = {
    "admin": Role.PROJECT_ADMIN,
    "operator": Role.PROJECT_OPERATOR,
    "submitter": Role.PROJECT_SUBMITTER,
    "viewer": Role.PROJECT_VIEWER,
}
_BOOTSTRAP_PRINCIPAL = Principal(
    subject=BOOTSTRAP_SUBJECT, grants=(RoleGrant(role=Role.FLEET_ADMIN, org_id=None, project_id=None),)
)


class _OIDCDiscovery(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    issuer: str = Field(min_length=1)
    jwks_uri: str = Field(min_length=1)


class _OIDCClaims(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    sub: str = Field(min_length=1)
    name: str | None = None
    eyvan_grants: tuple[RoleGrant, ...] = ()


class TokenVerifier(tp.Protocol):
    """Verify an OIDC bearer token and return normalized Eyvan identity."""

    async def verify(self, token: str) -> Principal: ...


class OIDCTokenVerifier:
    """PyJWT-backed verifier using an issuer's JWKS discovery endpoint."""

    def __init__(self, *, issuer: str, audience: str, jwks_url: str | None = None):
        self.issuer, self.audience, self._jwks_url = issuer, audience, jwks_url
        self._jwks: jwt.PyJWKClient | None = None
        self._discovery_lock = asyncio.Lock()

    async def _jwks_client(self) -> jwt.PyJWKClient:
        if self._jwks is not None:
            return self._jwks
        import httpx
        import jwt as pyjwt

        async with self._discovery_lock:
            if self._jwks is not None:
                return self._jwks
            jwks_url = self._jwks_url
            if jwks_url is None:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(f"{self.issuer.rstrip('/')}/.well-known/openid-configuration")
                    resp.raise_for_status()
                    disc = _OIDCDiscovery.model_validate_json(resp.content)
                if disc.issuer != self.issuer:
                    raise ValueError("OIDC discovery issuer does not match configured issuer")
                jwks_url = disc.jwks_uri
            self._jwks = pyjwt.PyJWKClient(jwks_url)
            return self._jwks

    async def verify(self, token: str) -> Principal:
        import jwt as pyjwt

        jwks = await self._jwks_client()

        def decode() -> _OIDCClaims:
            key = jwks.get_signing_key_from_jwt(token)
            claims = pyjwt.decode(
                token,
                key.key,
                algorithms=["RS256", "ES256"],
                audience=self.audience,
                issuer=self.issuer,
                options={"require": ["exp"]},
            )
            return _OIDCClaims.model_validate(claims)

        claims = await asyncio.to_thread(decode)
        return Principal(subject=claims.sub, display_name=claims.name, grants=claims.eyvan_grants)


def principal_from_claims(claims: tp.Mapping[str, JsonValue]) -> Principal:
    """Normalize OIDC claims with explicit ``eyvan_grants`` entries."""
    v = _OIDCClaims.model_validate(dict(claims))
    return Principal(subject=v.sub, display_name=v.name, grants=v.eyvan_grants)


def bootstrap_principal() -> Principal:
    """Return the single fleet-admin principal authenticated by a bootstrap token."""
    return _BOOTSTRAP_PRINCIPAL


def team_session_cookie_name(settings: EyvanSettings, request: Request) -> str:
    """Select exactly one cookie; only loopback HTTP development gets a non-Secure cookie."""
    if settings.dev_auth_enabled and not settings.tls_enabled and request.url.scheme == "http":
        parsed = urlsplit(settings.public_url)
        if (
            parsed.scheme.lower() == "http"
            and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS
            and request.url.hostname in _LOOPBACK_HOSTS
        ):
            return LOOPBACK_TEAM_SESSION_COOKIE
    return TEAM_SESSION_COOKIE


def require_dashboard_origin(settings: EyvanSettings, request: Request) -> None:
    """Check cookie writes against the configured dashboard origin, not the request Host."""
    origin = normalized_origin(settings.public_url, strict=True)
    if origin is None or request.headers.getlist("origin") != [origin]:
        raise HTTPException(status_code=403, detail="dashboard writes require a same-origin request")


@functools.lru_cache(maxsize=1)
def _local_owner() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "eyvan-dashboard"


def is_own_dashboard_request(request: Request) -> bool:
    """Return whether this is the loopback browser asking on behalf of the page we served."""
    hdrs = request.headers
    if hdrs.get("Sec-Fetch-Site") != "same-origin" or hdrs.get("Sec-Fetch-Mode") == "navigate":
        return False
    if not (host := hdrs.get("Host", "").strip().lower()):
        return False
    hostname = (host.split("]", 1)[0] + "]") if (host.startswith("[") and "]" in host) else host.rsplit(":", 1)[0]
    return hostname in _LOOPBACK_HOSTS


def _credential_matches(presented: str, expected: str) -> bool:
    try:
        return secrets.compare_digest(presented, expected)
    except TypeError:
        return False


class RequestAuthenticator:
    """Authenticate bearer tokens, cookie sessions, or dev headers when enabled."""

    def __init__(
        self,
        settings: EyvanSettings,
        *,
        verifier: TokenVerifier | None = None,
        local_development_credential: LocalDevelopmentCredential | None = None,
        dashboard_sessions: DashboardSessionStore | None = None,
    ):
        self.settings, self.verifier = settings, verifier
        self.local_development_credential = local_development_credential
        self.dashboard_sessions = dashboard_sessions
        self.bootstrap_token = settings.bootstrap_token or None

    async def authenticate(self, request: Request, *, interactive: bool = False) -> Principal:
        def _deny(detail: str, code: int = 401) -> tp.NoReturn:
            raise HTTPException(status_code=code, detail=detail)

        if interactive and any(header in request.headers for header in _NON_SESSION_HEADERS):
            _deny("an interactive dashboard session is required")

        if authorization := request.headers.get("Authorization", ""):
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not token:
                _deny("invalid Authorization header")
            if self.settings.team_mode and is_team_token(token):
                if (tp_p := await request.app.state.service.resolve_team_token(token)) is None:
                    _deny("this Eyvan token is invalid, expired or revoked; run `eyvan login` again")
                return tp_p
            if self.bootstrap_token is not None:
                if _credential_matches(token, self.bootstrap_token):
                    return _BOOTSTRAP_PRINCIPAL
                if self.verifier is None:
                    _deny("invalid bearer token")
            if self.verifier is None:
                _deny(
                    "no identity provider is configured. Set EYVAN_OIDC_ISSUER, or run "
                    "`eyvan head up --bootstrap-identity` and send its token as a bearer token",
                    503,
                )
            try:
                return await self.verifier.verify(token)
            except Exception as exc:
                raise HTTPException(status_code=401, detail="invalid bearer token") from exc

        if self.settings.team_mode and (
            team_cookie := request.cookies.get(team_session_cookie_name(self.settings, request))
        ):
            if interactive or request.method not in _SAFE_METHODS:
                require_dashboard_origin(self.settings, request)
            tp_p = await request.app.state.service.resolve_team_token(team_cookie, session_only=interactive)
            if tp_p is None:
                _deny("your session has ended; sign in again")
            return tp_p

        if self.dashboard_sessions is not None and (session_token := request.cookies.get(SESSION_COOKIE)):
            if interactive or request.method not in _SAFE_METHODS:
                require_dashboard_origin(self.settings, request)
            if (session := self.dashboard_sessions.resolve(session_token)) is None:
                _deny(DASHBOARD_SESSION_EXPIRED)
            if self.verifier is None:
                _deny("invalid dashboard session")
            try:
                principal = await self.verifier.verify(session.access_token)
            except Exception as exc:
                raise HTTPException(
                    status_code=401,
                    detail="the identity provider no longer accepts this dashboard session; sign in again",
                ) from exc
            if interactive and self.settings.team_mode:
                user = await request.app.state.service.get_team_user(principal.subject)
                if user is not None and user.disabled:
                    _deny("your session has ended; sign in again")
            return principal

        if interactive or not self.settings.dev_auth_enabled:
            _deny("authentication required")
        self._require_local_development_credential(request)
        return self._dev_principal(request)

    @property
    def own_dashboard_requires_local_credential(self) -> bool:
        """Return whether the browser dashboard must present the local credential."""
        return self.local_development_credential is not None and (self.settings.team_mode or self.verifier is not None)

    def _require_local_development_credential(self, request: Request) -> None:
        if (cred := self.local_development_credential) is None:
            return
        if (presented := request.headers.get(LOCAL_DEVELOPMENT_CREDENTIAL_HEADER)) is not None:
            if cred.matches(presented):
                return
            raise HTTPException(status_code=401, detail=LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL)
        if not self.own_dashboard_requires_local_credential and is_own_dashboard_request(request):
            return
        raise HTTPException(status_code=401, detail=LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL)

    @staticmethod
    def _dev_principal(request: Request) -> Principal:
        hdrs = request.headers
        own = is_own_dashboard_request(request)
        if not (subject := hdrs.get("X-Eyvan-User") or (_local_owner() if own else None)):
            raise HTTPException(status_code=401, detail="X-Eyvan-User is required")
        dflt = DEFAULT_DEVELOPMENT_SCOPE if own else None
        org_id, project_id = hdrs.get("X-Eyvan-Org") or dflt, hdrs.get("X-Eyvan-Project") or dflt
        raw_roles = hdrs.get("X-Eyvan-Roles", "fleet_admin" if own else "viewer")
        try:
            grants = tuple(
                RoleGrant(role=_DEV_ROLE_ALIASES.get(n) or Role(n), org_id=org_id, project_id=project_id)
                for p in raw_roles.split(",")
                if (n := p.strip().lower()) or True
            )
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return Principal(subject=subject, grants=grants)


async def authenticated_principal(request: Request) -> Principal:
    """Resolve the caller, then union the grants this plane issued itself."""
    return await _authenticated_principal(request, interactive=False)


async def interactive_principal(request: Request) -> Principal:
    """Require a same-origin dashboard session, never a bearer or development identity."""
    return await _authenticated_principal(request, interactive=True)


async def _authenticated_principal(request: Request, *, interactive: bool) -> Principal:
    # Keep the policy choice out of FastAPI's request-bound dependency parameters.
    auth: RequestAuthenticator = request.app.state.authenticator
    try:
        principal = await auth.authenticate(request, interactive=interactive)
        if interactive and principal.subject == BOOTSTRAP_SUBJECT:
            raise HTTPException(status_code=401, detail="an interactive dashboard session is required")
    except HTTPException as refusal:
        if auth.settings.auth_audit_enabled and refusal.status_code in {401, 403}:
            try:
                await request.app.state.service.record_authentication_failure(
                    route=getattr(request.scope.get("route"), "path", "unmatched"),
                    method=request.method,
                    status_code=refusal.status_code,
                )
            except Exception as err:
                logging.getLogger(__name__).error(
                    "authentication_audit_write_failed exception_type=%s", type(err).__name__
                )
        raise
    request.state.credential_grants = tuple(principal.grants)
    if (resolver := getattr(request.app.state, "grant_resolver", None)) is None or not (
        durable := await resolver(principal.subject)
    ):
        return principal
    seen = set(principal.grants)
    extra = tuple(g for g in durable if g not in seen and not seen.add(g))  # type: ignore[func-returns-value]
    return principal.model_copy(update={"grants": (*principal.grants, *extra)}) if extra else principal
