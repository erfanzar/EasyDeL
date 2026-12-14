# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Backend-for-frontend OIDC sessions for the Eyvan dashboard."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import threading
import time
import typing as tp
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse

from eyvan.config import EyvanSettings
from eyvan.server.api._http import finite_number, normalized_origin

if tp.TYPE_CHECKING:
    import httpx

SESSION_COOKIE = "__Host-eyvan_session"
TRANSACTION_COOKIE = "__Host-eyvan_oidc_tx"
_CALLBACK_PATH = "/api/v1/dashboard/auth/callback"
_METADATA_CACHE_TTL_S = 3600.0
_METADATA_CACHE_MAX = 128
_TOKEN_EXCHANGE_TIMEOUT_S = 10.0

OIDC_NOT_CONFIGURED = "OIDC is not configured on this control plane"
TRANSACTION_EXPIRED = "The sign-in transaction expired or is unknown. Sign in again."
STATE_MISMATCH = "The identity provider returned a mismatched sign-in state. Sign in again."
TOKEN_EXCHANGE_FAILED = "The identity provider refused the authorization code"
DASHBOARD_SESSION_EXPIRED = "Your dashboard session expired or is unknown. Sign in again."


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


class _Discovery(tp.TypedDict):
    issuer: str
    authorization_endpoint: str
    token_endpoint: str


@dataclass(slots=True)
class _Transaction:
    state: str
    nonce: str
    verifier: str
    expires_at: float


@dataclass(slots=True)
class DashboardSession:
    """Tokens minted for one dashboard session, held server-side only."""

    access_token: str
    id_token: str | None
    expires_at: float


class DashboardSessionStore:
    """Bounded single-process store for OIDC sign-in transactions and dashboard sessions."""

    _MAX_ENTRIES = 1024

    def __init__(self, *, session_ttl_s: int, transaction_ttl_s: int) -> None:
        if session_ttl_s <= 0:
            raise ValueError("dashboard session ttl must be positive")
        if transaction_ttl_s <= 0:
            raise ValueError("dashboard auth transaction ttl must be positive")
        self.session_ttl_s, self.transaction_ttl_s = session_ttl_s, transaction_ttl_s
        self._transactions: dict[str, _Transaction] = {}
        self._sessions: dict[str, DashboardSession] = {}
        self._lock = threading.Lock()

    def _put_bounded(self, store: dict[str, tp.Any], value: tp.Any, full_detail: str) -> str:
        token = _b64url(secrets.token_bytes(32))
        with self._lock:
            self._sweep_locked()
            if len(store) >= self._MAX_ENTRIES:
                raise HTTPException(status_code=503, detail=full_detail, headers={"Retry-After": "60"})
            store[token] = value
        return token

    def begin_transaction(self) -> tuple[str, str, str, str]:
        """Mint a single-use transaction; return ``(token, state, nonce, verifier)``."""
        tx = _Transaction(
            state=_b64url(secrets.token_bytes(24)),
            nonce=_b64url(secrets.token_bytes(24)),
            verifier=_b64url(secrets.token_bytes(48)),
            expires_at=time.monotonic() + self.transaction_ttl_s,
        )
        return self._put_bounded(self._transactions, tx, "too many pending sign-ins"), tx.state, tx.nonce, tx.verifier

    def pop_transaction(self, token: str) -> _Transaction | None:
        with self._lock:
            self._sweep_locked()
            return self._transactions.pop(token, None)

    @staticmethod
    def transaction_state_matches(transaction: _Transaction, presented: str) -> bool:
        return hmac.compare_digest(transaction.state.encode("utf-8"), presented.encode("utf-8"))

    def create_session(self, *, access_token: str, id_token: str | None, expires_in: int | float | None) -> str:
        sess = DashboardSession(
            access_token=access_token,
            id_token=id_token,
            expires_at=time.monotonic() + min(self.session_ttl_s, expires_in or self.session_ttl_s),
        )
        return self._put_bounded(self._sessions, sess, "dashboard session capacity reached")

    def resolve(self, token: str) -> DashboardSession | None:
        now = time.monotonic()
        with self._lock:
            if (session := self._sessions.get(token)) is None:
                return None
            if session.expires_at != 0.0 and session.expires_at <= now:
                self._sessions.pop(token, None)
                return None
            return session

    def drop(self, token: str) -> None:
        with self._lock:
            self._sessions.pop(token, None)

    def _sweep_locked(self) -> None:
        now = time.monotonic()
        for k in [k for k, tx in self._transactions.items() if tx.expires_at <= now]:
            del self._transactions[k]
        for k in [k for k, s in self._sessions.items() if s.expires_at != 0.0 and s.expires_at <= now]:
            del self._sessions[k]


_metadata_cache: dict[str, tuple[float, _Discovery]] = {}
_metadata_cache_lock = threading.Lock()


def _provider_endpoint(value: object, *, name: str) -> str:
    invalid = f"OIDC discovery returned an invalid {name} endpoint"
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value)
    ):
        raise HTTPException(status_code=502, detail=invalid)
    try:
        parsed: SplitResult = urlsplit(value)
        hostname, port = parsed.hostname, parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=invalid) from exc
    if (
        parsed.scheme != "https"
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or port == 0
        or (port is None and parsed.netloc.rsplit("@", 1)[-1].endswith(":"))
    ):
        raise HTTPException(status_code=502, detail=invalid)
    return value


def _provider_document(response: httpx.Response) -> dict[str, tp.Any]:
    try:
        doc = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="identity provider returned invalid JSON") from exc
    if not isinstance(doc, dict):
        raise HTTPException(status_code=502, detail="identity provider response must be a JSON object")
    return doc


async def _discover(issuer: str, client: httpx.AsyncClient) -> _Discovery:
    normalized = issuer.rstrip("/")
    now = time.monotonic()
    with _metadata_cache_lock:
        if (cached := _metadata_cache.get(normalized)) is not None and cached[0] > now and cached[1]["issuer"] == issuer:
            return cached[1]
    response = await client.get(f"{normalized}/.well-known/openid-configuration", headers={"Accept": "application/json"})
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"OIDC discovery failed with {response.status_code}")
    doc = _provider_document(response)
    discovered_issuer = doc.get("issuer")
    if not isinstance(discovered_issuer, str) or discovered_issuer != issuer:
        raise HTTPException(
            status_code=502, detail="OIDC discovery returned an issuer that does not match configuration"
        )
    discovery = _Discovery(
        issuer=discovered_issuer,
        authorization_endpoint=_provider_endpoint(doc.get("authorization_endpoint"), name="authorization"),
        token_endpoint=_provider_endpoint(doc.get("token_endpoint"), name="token"),
    )
    with _metadata_cache_lock:
        if len(_metadata_cache) >= _METADATA_CACHE_MAX:
            _metadata_cache.pop(next(iter(_metadata_cache)), None)
        _metadata_cache[normalized] = (time.monotonic() + _METADATA_CACHE_TTL_S, discovery)
    return discovery


def _decode_id_token_claims(token: str) -> dict[str, tp.Any]:
    try:
        seg = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(seg + "=" * (-len(seg) % 4)))
        return claims if isinstance(claims, dict) else {}
    except (IndexError, ValueError, json.JSONDecodeError, binascii.Error, UnicodeDecodeError):
        return {}


def _nonce_matches(claims: dict[str, tp.Any], expected: str) -> bool:
    token_nonce = claims.get("nonce")
    return isinstance(token_nonce, str) and token_nonce.isascii() and hmac.compare_digest(token_nonce, expected)


def _validate_id_token_claims(claims: dict[str, tp.Any], *, issuer: str, client_id: str, nonce: str) -> bool:
    if claims.get("iss") != issuer or not isinstance(claims.get("sub"), str) or not claims["sub"]:
        return False
    aud = claims.get("aud")
    audiences = (
        [aud]
        if isinstance(aud, str) and aud
        else (aud if isinstance(aud, list) and all(isinstance(i, str) and i for i in aud) else [])
    )
    if client_id not in audiences:
        return False
    azp = claims.get("azp")
    if (len(audiences) > 1 or "azp" in claims) and (not isinstance(azp, str) or azp != client_id):
        return False
    exp = finite_number(claims.get("exp"))
    return _nonce_matches(claims, nonce) and exp is not None and exp > time.time()


def _cookie_spec(key: str, token: str, max_age_s: int) -> dict[str, tp.Any]:
    return {
        "key": key,
        "value": token,
        "max_age": max_age_s,
        "httponly": True,
        "secure": True,
        "samesite": "lax",
        "path": "/",
    }


def _session_cookie(token: str, max_age_s: int) -> dict[str, tp.Any]:
    return _cookie_spec(SESSION_COOKIE, token, max_age_s)


def _transaction_cookie(token: str, max_age_s: int) -> dict[str, tp.Any]:
    return _cookie_spec(TRANSACTION_COOKIE, token, max_age_s)


def _delete_host_cookie(response: Response, key: str) -> None:
    response.delete_cookie(key=key, path="/", httponly=True, secure=True, samesite="lax")


def register_dashboard_auth_routes(app: FastAPI, *, settings: EyvanSettings, store: DashboardSessionStore) -> None:
    """Mount the BFF login/callback/logout endpoints on an application."""

    @asynccontextmanager
    async def _provider_client(request: Request) -> tp.AsyncIterator[httpx.AsyncClient]:
        import httpx as _httpx

        existing = getattr(request.app.state, "dashboard_http_client", None)
        try:
            if existing is not None:
                yield existing
            else:
                async with _httpx.AsyncClient(timeout=_TOKEN_EXCHANGE_TIMEOUT_S) as client:
                    yield client
        except _httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="identity provider request failed; retry sign-in") from exc

    def _redirect_uri() -> str:
        return f"{settings.public_url.rstrip('/')}{_CALLBACK_PATH}"

    def _require_oidc() -> tuple[str, str]:
        if not settings.oidc_issuer or not settings.oidc_dashboard_client_id:
            raise HTTPException(status_code=404, detail=OIDC_NOT_CONFIGURED)
        return settings.oidc_issuer, settings.oidc_dashboard_client_id

    @app.get("/api/v1/dashboard/auth/login", include_in_schema=False)
    async def dashboard_login(request: Request) -> RedirectResponse:
        issuer, client_id = _require_oidc()
        async with _provider_client(request) as client:
            discovery = await _discover(issuer, client)
        token, state, nonce, verifier = store.begin_transaction()
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": _redirect_uri(),
            "scope": "openid profile email",
            "audience": settings.oidc_audience,
            "state": state,
            "nonce": nonce,
            "code_challenge": _b64url(hashlib.sha256(verifier.encode("ascii")).digest()),
            "code_challenge_method": "S256",
        }
        ep = urlsplit(discovery["authorization_endpoint"])
        query = urlencode(
            [*[(k, v) for k, v in parse_qsl(ep.query, keep_blank_values=True) if k not in params], *params.items()]
        )
        resp = RedirectResponse(ep._replace(query=query).geturl(), status_code=status.HTTP_307_TEMPORARY_REDIRECT)
        resp.set_cookie(**_transaction_cookie(token, store.transaction_ttl_s))
        return resp

    @app.get(_CALLBACK_PATH, include_in_schema=False)
    async def dashboard_callback(
        request: Request,
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
        error_description: str | None = Query(default=None),
    ) -> RedirectResponse:
        del error_description
        issuer, client_id = _require_oidc()
        if not state or (error is None and not code):
            raise HTTPException(status_code=400, detail="code and state are required")
        tx_tok = request.cookies.get(TRANSACTION_COOKIE, "")
        transaction = store.pop_transaction(tx_tok) if tx_tok else None
        if transaction is None:
            raise HTTPException(status_code=400, detail=TRANSACTION_EXPIRED)
        if not store.transaction_state_matches(transaction, state):
            raise HTTPException(status_code=400, detail=STATE_MISMATCH)
        if error is not None:
            detail = (
                "sign-in was cancelled or denied by the identity provider"
                if error == "access_denied"
                else "sign-in failed at the identity provider; please try again"
            )
            resp = RedirectResponse(f"/?{urlencode({'auth_error': detail})}")
            _delete_host_cookie(resp, TRANSACTION_COOKIE)
            return resp

        async with _provider_client(request) as client:
            discovery = await _discover(issuer, client)
            exchange = await client.post(
                discovery["token_endpoint"],
                headers={"Accept": "application/json"},
                data={
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "code": code,
                    "redirect_uri": _redirect_uri(),
                    "code_verifier": transaction.verifier,
                },
            )

        def _bad(detail: str) -> tp.NoReturn:
            raise HTTPException(status_code=502, detail=detail)

        if exchange.status_code >= 400:
            _bad(f"{TOKEN_EXCHANGE_FAILED} (status {exchange.status_code})")
        tok_resp = _provider_document(exchange)
        access_token = tok_resp.get("access_token")
        if (
            not isinstance(access_token, str)
            or not access_token
            or str(tok_resp.get("token_type", "")).lower() != "bearer"
        ):
            _bad("the identity provider's token response did not contain a bearer access token")
        id_token = tok_resp.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            _bad("identity provider did not return an OIDC ID token")
        claims = _decode_id_token_claims(id_token)
        if not _nonce_matches(claims, transaction.nonce):
            _bad("the identity provider's ID token nonce could not be verified")
        if not _validate_id_token_claims(claims, issuer=issuer, client_id=client_id, nonce=transaction.nonce):
            _bad("the identity provider's ID token claims could not be verified")
        provider_ttl: float | None = None
        if "expires_in" in tok_resp and (
            (provider_ttl := finite_number(tok_resp["expires_in"])) is None or provider_ttl <= 0
        ):
            _bad("identity provider returned an invalid token lifetime")
        session_token = store.create_session(access_token=access_token, id_token=id_token, expires_in=provider_ttl)
        resp = RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
        resp.set_cookie(**_session_cookie(session_token, store.session_ttl_s))
        _delete_host_cookie(resp, TRANSACTION_COOKIE)
        return resp

    @app.post("/api/v1/dashboard/auth/logout", include_in_schema=False)
    async def dashboard_logout(request: Request) -> Response:
        token, origin = request.cookies.get(SESSION_COOKIE), request.headers.get("origin")
        if (token or origin is not None) and origin != (normalized_origin(settings.public_url) or ""):
            raise HTTPException(status_code=403, detail="dashboard writes require a same-origin request")
        if token:
            store.drop(token)
        resp = Response(status_code=204)
        _delete_host_cookie(resp, SESSION_COOKIE)
        return resp


__all__ = (
    "DASHBOARD_SESSION_EXPIRED",
    "SESSION_COOKIE",
    "TRANSACTION_COOKIE",
    "DashboardSession",
    "DashboardSessionStore",
    "register_dashboard_auth_routes",
)
