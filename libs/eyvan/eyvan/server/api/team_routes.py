# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Team-mode HTTP routes: sign-in, invites, personal API tokens, and users."""

from __future__ import annotations

import typing as tp

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from pydantic import Field

from eyvan.config import EyvanSettings
from eyvan.identity.team_secrets import TEAM_SESSION_COOKIE, SignInThrottle
from eyvan.records import ApiTokenRecord, InviteRecord, Permission, Principal, Role, RoleGrant, TeamTier, UserRecord
from eyvan.server.api._http import IdempotencyHeader, StrictModel, iso_or_none
from eyvan.server.api.auth import authenticated_principal, require_dashboard_origin, team_session_cookie_name

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


def require_team_mode(request: Request) -> None:
    """Answer 404 for every team route unless this plane runs team mode."""
    if not getattr(request.app.state, "team_mode", False):
        raise HTTPException(status_code=404, detail="team mode is not enabled")


_On = tp.Annotated[None, Depends(require_team_mode)]


class LoginBody(StrictModel):
    email: str = Field(min_length=1, max_length=320)
    password: str = Field(min_length=1, max_length=1024)
    token_name: str | None = Field(default=None, min_length=1, max_length=64)


class _OptScopeBody(StrictModel):
    org_id: str | None = Field(default=None, max_length=128)
    project_id: str | None = Field(default=None, max_length=128)


class InviteBody(_OptScopeBody):
    email: str = Field(min_length=3, max_length=320)
    subject: str = Field(min_length=1, max_length=64)
    role: Role | None = None
    tier: TeamTier | None = None


class TierBody(_OptScopeBody):
    tier: TeamTier


class InviteTokenBody(StrictModel):
    token: str = Field(min_length=8, max_length=128)


class AcceptBody(InviteTokenBody):
    password: str = Field(min_length=1, max_length=1024)
    display_name: str = Field(default="", max_length=128)


class TokenBody(StrictModel):
    name: str = Field(min_length=1, max_length=64)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class RulesBody(StrictModel):
    """Per-account governance rules: ``null`` clears a rule, omitted keys keep stored values."""

    allowed_fleets: list[str] | None = Field(default=None, max_length=64)
    approval_tpu_threshold: int | None = Field(default=None, ge=0, le=1_000_000)
    guaranteed_tpu_units: int | None = Field(default=None, ge=0, le=1_000_000)
    max_tpu_units: int | None = Field(default=None, ge=0, le=1_000_000)
    max_cpu_units: float | None = Field(default=None, ge=0, le=1_000_000, strict=True)
    max_gpu_units: int | None = Field(default=None, ge=0, le=1_000_000)
    can_borrow: bool | None = Field(default=None, strict=True)


class ReclaimBody(StrictModel):
    tpu_units: int = Field(ge=1, le=1_000_000)
    reason: str = Field(default="", max_length=400)


class WorkloadReclaimBody(StrictModel):
    reason: str = Field(min_length=1, max_length=500)


_RULE_FIELDS = ("approval_tpu_threshold", "guaranteed_tpu_units", "max_tpu_units", "max_cpu_units", "max_gpu_units")


def user_document(user: UserRecord, tier: TeamTier | None = None) -> dict[str, tp.Any]:
    """Public view of an account; never includes the password hash."""
    derived = tier if tier is not None else (TeamTier.TRUSTED if user.trusted else TeamTier.USER)
    rules: dict[str, tp.Any] = {
        "allowed_fleets": None if user.allowed_fleets is None else list(user.allowed_fleets),
        **{f: getattr(user, f) for f in _RULE_FIELDS},
    }
    doc: dict[str, tp.Any] = {
        "subject": user.subject,
        "email": user.email,
        "display_name": user.display_name,
        "disabled": user.disabled,
        "created_at": user.created_at.isoformat(),
        "created_by": user.created_by,
        "tier": derived.value,
        "trusted": user.trusted,
        "rules": rules,
    }
    if user.can_borrow is not None:
        rules["can_borrow"] = doc["can_borrow"] = user.can_borrow
    return doc


_TOK_FIELDS = ("id", "name", "prefix")
_TOK_ISO = ("expires_at", "last_used_at", "revoked_at")


def token_document(record: ApiTokenRecord) -> dict[str, tp.Any]:
    """Public view of a token; never includes its hash."""
    return {
        **{f: getattr(record, f) for f in _TOK_FIELDS},
        "created_at": record.created_at.isoformat(),
        **{f: iso_or_none(getattr(record, f)) for f in _TOK_ISO},
    }


def invite_document(invite: InviteRecord) -> dict[str, tp.Any]:
    return {
        "id": invite.id,
        "email": invite.email,
        "subject": invite.subject,
        "roles": [g.model_dump(mode="json") for g in invite.grants],
        "created_by": invite.created_by,
        "created_at": invite.created_at.isoformat(),
        "expires_at": invite.expires_at.isoformat(),
        "accepted_at": iso_or_none(invite.accepted_at),
        "revoked": invite.revoked,
    }


def register_team_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    """Register team account routes; all except ``status`` answer 404 when team mode is off."""
    throttle = SignInThrottle()
    app.state.team_sign_in_throttle = throttle
    app.state.team_mode = settings.team_mode
    ttl = settings.dashboard_session_ttl_s

    def set_session(request: Request, response: Response, raw: str) -> None:
        name = team_session_cookie_name(settings, request)
        response.set_cookie(
            key=name,
            value=raw,
            max_age=ttl,
            httponly=True,
            secure=name == TEAM_SESSION_COOKIE,
            samesite="strict",
            path="/",
        )

    async def document(user: UserRecord) -> dict[str, tp.Any]:
        return user_document(user, (await service.team_tiers((user.subject,))).get(user.subject))

    @app.get("/api/v1/team/status", tags=["team"])
    async def team_status() -> dict[str, tp.Any]:
        """Report whether this plane runs team accounts (unauthenticated)."""
        return {"team_mode": settings.team_mode}

    @app.post("/api/v1/team/login", tags=["team"])
    async def team_login(body: LoginBody, request: Request, response: Response, _on: _On) -> dict[str, tp.Any]:
        """Sign in with user name (or email) and password; sets an HttpOnly session cookie."""
        key = body.email.strip().lower()
        if throttle.blocked(key):
            raise HTTPException(
                status_code=429,
                detail="too many failed sign-ins; wait a minute and try again",
                headers={"Retry-After": "60"},
            )
        if (
            result := await service.password_login(key, body.password, session_ttl_s=ttl, token_name=body.token_name)
        ) is None:
            throttle.failed(key)
            raise HTTPException(status_code=401, detail="wrong user name or password")
        throttle.succeeded(key)
        user, record, raw = result
        payload: dict[str, tp.Any] = {"user": await document(user), "expires_at": iso_or_none(record.expires_at)}
        if body.token_name is not None:
            payload.update(token=raw, record=token_document(record))
        else:
            set_session(request, response, raw)
        return payload

    @app.post("/api/v1/team/logout", tags=["team"])
    async def team_logout(request: Request, response: Response, _on: _On) -> dict[str, tp.Any]:
        """End the dashboard's cookie session."""
        require_dashboard_origin(settings, request)
        name = team_session_cookie_name(settings, request)
        if cookie := request.cookies.get(name):
            await service.end_session(cookie)
        response.delete_cookie(key=name, path="/", httponly=True, secure=name == TEAM_SESSION_COOKIE, samesite="strict")
        return {"signed_out": True}

    @app.get("/api/v1/team/me", tags=["team"])
    async def team_me(principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        """Return who the caller is and the grants this plane resolved for them."""
        user = await service.get_team_user(principal.subject)
        fleet_admin = any(g.role is Role.FLEET_ADMIN for g in principal.grants)
        user_view = None if user is None else await document(user)
        tier = user_view["tier"] if user_view is not None else (TeamTier.ADMIN.value if fleet_admin else None)
        return {
            "subject": principal.subject,
            "display_name": principal.display_name,
            "user": user_view,
            "tier": tier,
            "grants": [g.model_dump(mode="json") for g in principal.grants],
            "fleet_admin": fleet_admin,
        }

    @app.post("/api/v1/team/tokens", status_code=201, tags=["team"])
    async def create_team_token(body: TokenBody, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        """Mint a personal API token; the raw value is returned only here."""
        record, raw = await service.create_api_token(principal, name=body.name, expires_in_days=body.expires_in_days)
        return {"token": raw, "record": token_document(record)}

    @app.get("/api/v1/team/tokens", tags=["team"])
    async def list_team_tokens(principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return {"tokens": [token_document(i) for i in await service.list_api_tokens(principal)]}

    @app.delete("/api/v1/team/tokens/{token_id}", tags=["team"])
    async def revoke_team_token(token_id: str, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return token_document(await service.revoke_api_token(principal, token_id))

    @app.post("/api/v1/team/invites", status_code=201, tags=["team"])
    async def create_team_invite(body: InviteBody, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        """Invite someone; the link is returned once and should be sent privately."""
        if body.role is not None and body.tier is not None:
            raise HTTPException(status_code=400, detail="pass tier or role, not both")
        grants: tuple[RoleGrant, ...] = ()
        trusted = False
        try:
            if body.role is not None:
                grants = (RoleGrant(role=body.role, org_id=body.org_id, project_id=body.project_id),)
            elif body.tier is TeamTier.ADMIN:
                grants = (RoleGrant(role=Role.FLEET_ADMIN),)
            elif body.tier is not None:
                if not body.org_id or not body.project_id:
                    raise ValueError(f"the {body.tier.value} tier needs an org_id and a project_id")
                role = Role.PROJECT_OPERATOR if body.tier is TeamTier.TRUSTED else Role.PROJECT_SUBMITTER
                grants = (RoleGrant(role=role, org_id=body.org_id, project_id=body.project_id),)
                trusted = body.tier is TeamTier.TRUSTED
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from None
        invite, raw = await service.invite_user(
            principal, email=body.email, subject=body.subject, grants=grants, trusted=trusted
        )
        return {
            "invite": invite_document(invite),
            "url": f"{settings.public_url.rstrip('/')}/#/accept-invite/{raw}",
            "token": raw,
        }

    @app.get("/api/v1/team/invites", tags=["team"])
    async def list_team_invites(principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return {"invites": [invite_document(i) for i in await service.list_invites(principal)]}

    @app.delete("/api/v1/team/invites/{invite_id}", tags=["team"])
    async def revoke_team_invite(invite_id: str, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return invite_document(await service.revoke_invite(principal, invite_id))

    @app.post("/api/v1/team/invites/preview", tags=["team"])
    async def preview_team_invite(body: InviteTokenBody, _on: _On) -> dict[str, tp.Any]:
        """Show who an invite is for (unauthenticated: the token is the authority)."""
        if (invite := await service.preview_invite(body.token)) is None:
            raise HTTPException(status_code=404, detail="this invite is invalid, expired or already used")
        return {"email": invite.email, "subject": invite.subject, "expires_at": invite.expires_at.isoformat()}

    @app.post("/api/v1/team/invites/accept", tags=["team"])
    async def accept_team_invite(body: AcceptBody, request: Request, response: Response, _on: _On) -> dict[str, tp.Any]:
        """Create the account from an invite, set its password, and sign in."""
        try:
            user, record, raw = await service.accept_invite(
                body.token, password=body.password, display_name=body.display_name, session_ttl_s=ttl
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from None
        set_session(request, response, raw)
        return {"user": await document(user), "expires_at": iso_or_none(record.expires_at)}

    @app.get("/api/v1/team/users", tags=["team"])
    async def list_team_users(principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        users, tiers = await service.list_team_users(principal), await service.team_tiers()
        return {"users": [user_document(u, tiers.get(u.subject)) for u in users]}

    @app.post("/api/v1/team/users/{subject}/disable", tags=["team"])
    async def disable_team_user(subject: str, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return await document(await service.set_user_disabled(principal, subject, disabled=True))

    @app.post("/api/v1/team/users/{subject}/enable", tags=["team"])
    async def enable_team_user(subject: str, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        return await document(await service.set_user_disabled(principal, subject, disabled=False))

    @app.put("/api/v1/team/users/{subject}/tier", tags=["team"])
    async def set_team_user_tier(subject: str, body: TierBody, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        """Make an account admin, trusted, or user (fleet admins)."""
        return await document(
            await service.set_user_tier(principal, subject, body.tier, org_id=body.org_id, project_id=body.project_id)
        )

    @app.put("/api/v1/team/users/{subject}/rules", tags=["team"])
    async def set_team_user_rules(subject: str, body: RulesBody, principal: _Principal, _on: _On) -> dict[str, tp.Any]:
        """Update the supplied rules, including hard CPU, GPU, and TPU caps (fleet admins)."""
        return await document(
            await service.set_user_rules(principal, subject, **{n: getattr(body, n) for n in body.model_fields_set})
        )

    @app.get("/api/v1/team/reclaim/plan", tags=["team"])
    async def plan_team_reclaim(
        principal: _Principal, _on: _On, tpu_units: tp.Annotated[int, Query(ge=1, le=1_000_000)]
    ) -> dict[str, tp.Any]:
        """Compute what reclaiming ``tpu_units`` for the caller would take."""
        plan = await service.plan_reclaim_for(principal, tpu_units=tpu_units)
        doc: dict[str, tp.Any] = {
            "allowed": plan.allowed,
            "reason": plan.reason,
            "freed_tpu_units": plan.freed_tpu_units,
            "requester_usage": plan.requester_usage,
            "requester_guarantee": plan.requester_guarantee,
        }
        if service.authorizer.allows(principal, Permission.MANAGE_FLEET):
            doc.update(victims=list(plan.victims), borrowed_by=dict(plan.borrowed_by or {}))
        return doc

    @app.post("/api/v1/team/reclaim", tags=["team"])
    async def reclaim_team_borrowed(
        body: ReclaimBody,
        principal: _Principal,
        _on: _On,
        idempotency_key: tp.Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=160)],
    ) -> dict[str, tp.Any]:
        """Take back borrowed capacity for the caller, checkpointing each victim first."""
        plan, issued = await service.reclaim_borrowed(
            principal, tpu_units=body.tpu_units, reason=body.reason, idempotency_key=idempotency_key
        )
        doc: dict[str, tp.Any] = {
            "allowed": plan.allowed,
            "freed_tpu_units": plan.freed_tpu_units,
            "reclaimed": len(issued),
        }
        if service.authorizer.allows(principal, Permission.MANAGE_FLEET):
            doc["victims"] = issued
        return doc

    @app.post("/api/v1/team/workloads/{workload_id}/reclaim", tags=["team"])
    async def reclaim_team_workload(
        workload_id: str, body: WorkloadReclaimBody, principal: _Principal, _on: _On, idempotency_key: IdempotencyHeader
    ) -> dict[str, tp.Any]:
        """Checkpoint, stop, and requeue one running workload (fleet admins)."""
        wl, replayed = await service.reclaim_workload(
            principal, workload_id, idempotency_key=idempotency_key, reason=body.reason
        )
        return {"id": wl.id, "state": wl.state.value, "replayed": replayed}


__all__ = ("TEAM_SESSION_COOKIE", "register_team_routes")
