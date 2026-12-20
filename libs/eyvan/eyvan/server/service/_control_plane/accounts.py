# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Team-mode accounts: invites, password sign-in, personal API tokens."""

from __future__ import annotations

import asyncio
import secrets
import typing as tp
from datetime import datetime, timedelta

from eyvan.domain.governance import enabled_fleet_admins, team_tier
from eyvan.identity.team_secrets import hash_password, is_team_token, new_secret, token_hash, verify_password
from eyvan.records import ApiTokenRecord, InviteRecord, TeamTier, UserRecord
from eyvan.server.service._control_plane import shared as _sh

if tp.TYPE_CHECKING:
    from eyvan.server.persistence.base import Repository
    from eyvan.server.service.authz import Authorizer

INVITE_TTL = timedelta(days=7)
BOOTSTRAP_ACTOR = "eyvan-bootstrap"
_TOUCH_INTERVAL = timedelta(minutes=1)


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _event(
    actor: str, entity_type: str, entity_id: str, action: str, payload: dict[str, tp.Any] | None = None
) -> _sh.AuditEvent:
    return _sh.build_audit_event(
        actor=actor, entity_type=entity_type, entity_id=entity_id, action=action, payload=payload
    )


def _build_invite(
    email: str,
    subject: str,
    grants: tuple[_sh.rec.RoleGrant, ...],
    created_by: str,
    ttl: timedelta,
    trusted: bool = False,
) -> tuple[InviteRecord, str, datetime]:
    raw, digest = new_secret("eyvinv_")
    now = _sh.utcnow()
    try:
        invite = InviteRecord(
            id=_id("inv"),
            email=email,
            subject=subject,
            grants=grants,
            token_hash=digest,
            created_by=created_by,
            created_at=now,
            expires_at=now + ttl,
            trusted=trusted,
        )
    except ValueError as exc:
        raise _sh.InputError(str(exc)) from exc
    return invite, raw, now


class AccountsMixin:
    """Transactional team-account operations."""

    if tp.TYPE_CHECKING:
        repository: Repository
        authorizer: Authorizer

        def _require_grant_administration(self, principal: _sh.Principal, grant: _sh.rec.RoleGrant) -> None: ...

    def _require_account_administration(self, principal: _sh.Principal) -> None:
        if not self.authorizer.allows(principal, _sh.Permission.MANAGE_FLEET):
            raise _sh.AuthorizationError(f"{principal.subject!r} may not administer team accounts")

    async def invite_user(
        self,
        principal: _sh.Principal,
        *,
        email: str,
        subject: str,
        grants: tuple[_sh.rec.RoleGrant, ...] = (),
        trusted: bool = False,
        ttl: timedelta = INVITE_TTL,
    ) -> tuple[InviteRecord, str]:
        if trusted or not grants:
            self._require_account_administration(principal)
        for grant in grants:
            self._require_grant_administration(principal, grant)
        clean_email = email.strip().lower()
        invite, raw, now = _build_invite(clean_email, subject, grants, principal.subject, ttl, trusted)
        async with self.repository.transaction() as tx:
            if await tx.get_user(subject) is not None:
                raise _sh.ConflictError(f"user {subject!r} already exists")
            if await tx.get_user_by_email(clean_email) is not None:
                raise _sh.ConflictError(f"an account for {clean_email} already exists")
            for pending in await tx.list_invites():
                if pending.open_at(now) and (pending.subject == subject or pending.email == clean_email):
                    raise _sh.ConflictError(f"an open invite for {clean_email} already exists; revoke it first")
            await tx.put_invite(invite)
            payload: dict[str, tp.Any] = {
                "email": clean_email,
                "subject": subject,
                "roles": [g.role.value for g in grants],
                **({"trusted": True} if trusted else {}),
            }
            await tx.append_event(_event(principal.subject, "invite", invite.id, "invite.created", payload))
        return invite, raw

    async def bootstrap_admin_invite(
        self, *, email: str, subject: str, created_by: str = BOOTSTRAP_ACTOR, ttl: timedelta = INVITE_TTL
    ) -> tuple[InviteRecord, str]:
        clean_email = email.strip().lower()
        invite, raw, now = _build_invite(
            clean_email, subject.strip().lower(), (_sh.rec.RoleGrant(role=_sh.rec.Role.FLEET_ADMIN),), created_by, ttl
        )
        async with self.repository.transaction() as tx:
            if await tx.list_users():
                raise _sh.ConflictError(
                    "this plane already has team accounts; an existing fleet admin invites people from "
                    "Settings or with `eyvan users invite`"
                )
            for pending in await tx.list_invites():
                if not pending.open_at(now):
                    continue
                if pending.created_by != created_by:
                    raise _sh.ConflictError(
                        f"an open invite for {pending.email} already exists; revoke it before bootstrapping"
                    )
                await tx.put_invite(pending.model_copy(update={"revoked": True}))
                await tx.append_event(_event(created_by, "invite", pending.id, "invite.revoked", {"replaced": True}))
            await tx.put_invite(invite)
            payload = {
                "email": clean_email,
                "subject": invite.subject,
                "roles": [_sh.rec.Role.FLEET_ADMIN.value],
                "bootstrap": True,
            }
            await tx.append_event(_event(created_by, "invite", invite.id, "invite.created", payload))
        return invite, raw

    async def list_invites(self, principal: _sh.Principal) -> list[InviteRecord]:
        self._require_account_administration(principal)
        async with _sh.read_view(self.repository) as tx:
            return await tx.list_invites()

    async def revoke_invite(self, principal: _sh.Principal, invite_id: str) -> InviteRecord:
        self._require_account_administration(principal)
        async with self.repository.transaction() as tx:
            invite = _sh.require_record(await tx.get_invite(invite_id), "invite", invite_id)
            if invite.revoked or invite.accepted_at is not None:
                return invite
            revoked = invite.model_copy(update={"revoked": True})
            await tx.put_invite(revoked)
            await tx.append_event(_event(principal.subject, "invite", invite_id, "invite.revoked"))
            return revoked

    async def preview_invite(self, raw: str) -> InviteRecord | None:
        async with _sh.read_view(self.repository) as tx:
            invite = await tx.get_invite_by_token_hash(token_hash(raw))
        return invite if invite is not None and invite.open_at(_sh.utcnow()) else None

    async def accept_invite(
        self, raw: str, *, password: str, display_name: str = "", session_ttl_s: int
    ) -> tuple[UserRecord, ApiTokenRecord, str]:
        encoded = await asyncio.to_thread(hash_password, password)
        digest = token_hash(raw)
        now = _sh.utcnow()
        async with self.repository.transaction() as tx:
            invite = await tx.get_invite_by_token_hash(digest)
            if invite is None or not invite.open_at(now):
                raise _sh.NotFoundError("this invite is invalid, expired or already used")
            if await tx.get_user(invite.subject) is not None or await tx.get_user_by_email(invite.email) is not None:
                raise _sh.ConflictError("an account for this invite already exists")
            user = UserRecord(
                subject=invite.subject,
                email=invite.email,
                display_name=display_name.strip()[:128],
                password_hash=encoded,
                created_by=invite.created_by,
                created_at=now,
                updated_at=now,
                trusted=invite.trusted,
            )
            await tx.put_user(user)
            await tx.put_invite(invite.model_copy(update={"accepted_at": now}))
            for grant in invite.grants:
                await tx.put_role_grant(
                    _sh.rec.RoleGrantRecord(
                        subject=user.subject,
                        grant=grant,
                        reason=f"invite {invite.id}",
                        granted_by=invite.created_by,
                        granted_at=now,
                    )
                )
            record, session = self._mint_token(user.subject, "dashboard", "session", session_ttl_s)
            await tx.put_api_token(record)
            await tx.append_event(
                _event(user.subject, "user", user.subject, "user.created", {"invite": invite.id, "email": user.email})
            )
        return user, record, session

    @staticmethod
    def _mint_token(
        subject: str, name: str, kind: tp.Literal["session", "api"], ttl_s: float | None
    ) -> tuple[ApiTokenRecord, str]:
        raw, digest = new_secret()
        now = _sh.utcnow()
        try:
            record = ApiTokenRecord(
                id=_id("tok"),
                subject=subject,
                name=name,
                kind=kind,
                token_hash=digest,
                prefix=raw[:10],
                created_at=now,
                expires_at=None if ttl_s is None else now + timedelta(seconds=ttl_s),
            )
        except ValueError as exc:
            raise _sh.InputError(str(exc)) from exc
        return record, raw

    async def password_login(
        self, email: str, password: str, *, session_ttl_s: int, token_name: str | None = None
    ) -> tuple[UserRecord, ApiTokenRecord, str] | None:
        ident = email.strip().lower()
        async with _sh.read_view(self.repository) as tx:
            user = await (tx.get_user_by_email(ident) if "@" in ident else tx.get_user(ident))
        stored = user.password_hash if user is not None and not user.disabled else None
        if not await asyncio.to_thread(verify_password, password, stored):
            return None
        assert user is not None
        record, raw = (
            self._mint_token(user.subject, "dashboard", "session", session_ttl_s)
            if token_name is None
            else self._mint_token(user.subject, token_name.strip(), "api", None)
        )
        async with self.repository.transaction() as tx:
            await tx.put_api_token(record)
            await tx.append_event(
                _event(user.subject, "user", user.subject, "user.signed_in", {"kind": record.kind, "token": record.id})
            )
        return user, record, raw

    async def resolve_team_token(self, raw: str, *, session_only: bool = False) -> _sh.Principal | None:
        """Check the stored token kind and account in the same transaction as expiry and revocation."""
        if not is_team_token(raw):
            return None
        now = _sh.utcnow()
        async with self.repository.transaction() as tx:
            record = await tx.get_api_token_by_hash(token_hash(raw))
            if record is None or not record.active_at(now) or (session_only and record.kind != "session"):
                return None
            user = await tx.get_user(record.subject)
            if user is None or user.disabled:
                return None
            if record.last_used_at is None or now - record.last_used_at > _TOUCH_INTERVAL:
                await tx.put_api_token(record.model_copy(update={"last_used_at": now}))
        principal = _sh.Principal(subject=user.subject, display_name=user.display_name or None)
        principal._team_token_id = record.id
        return principal

    async def end_session(self, raw: str) -> None:
        if not is_team_token(raw):
            return
        async with self.repository.transaction() as tx:
            record = await tx.get_api_token_by_hash(token_hash(raw))
            if record is not None and record.revoked_at is None:
                await tx.put_api_token(record.model_copy(update={"revoked_at": _sh.utcnow()}))

    async def get_team_user(self, subject: str) -> UserRecord | None:
        async with _sh.read_view(self.repository) as tx:
            return await tx.get_user(subject)

    async def create_api_token(
        self, principal: _sh.Principal, *, name: str, expires_in_days: int | None = None
    ) -> tuple[ApiTokenRecord, str]:
        if expires_in_days is not None and not 1 <= expires_in_days <= 3650:
            raise _sh.InputError("expires_in_days must be between 1 and 3650")
        async with self.repository.transaction() as tx:
            user = await tx.get_user(principal.subject)
            if user is None or user.disabled:
                raise _sh.AuthorizationError("personal API tokens need a team account; sign in with one")
            ttl = None if expires_in_days is None else expires_in_days * 86400
            record, raw = self._mint_token(user.subject, name.strip(), "api", ttl)
            await tx.put_api_token(record)
            await tx.append_event(
                _event(principal.subject, "api_token", record.id, "api_token.created", {"name": record.name})
            )
        return record, raw

    async def list_api_tokens(self, principal: _sh.Principal, *, subject: str | None = None) -> list[ApiTokenRecord]:
        target = subject or principal.subject
        if target != principal.subject:
            self._require_account_administration(principal)
        async with _sh.read_view(self.repository) as tx:
            return [item for item in await tx.list_api_tokens(subject=target) if item.kind == "api"]

    async def revoke_api_token(self, principal: _sh.Principal, token_id: str) -> ApiTokenRecord:
        async with self.repository.transaction() as tx:
            record = _sh.require_record(await tx.get_api_token(token_id), "token", token_id)
            if record.subject != principal.subject:
                self._require_account_administration(principal)
            if record.revoked_at is not None:
                return record
            revoked = record.model_copy(update={"revoked_at": _sh.utcnow()})
            await tx.put_api_token(revoked)
            await tx.append_event(_event(principal.subject, "api_token", token_id, "api_token.revoked"))
            return revoked

    async def list_team_users(self, principal: _sh.Principal) -> list[UserRecord]:
        self._require_account_administration(principal)
        async with _sh.read_view(self.repository) as tx:
            return await tx.list_users()

    async def team_tiers(self, subjects: tuple[str, ...] | None = None) -> dict[str, TeamTier]:
        now = _sh.utcnow()
        async with _sh.read_view(self.repository) as tx:
            users = await tx.list_users()
            grants = await tx.list_role_grants()
        wanted = None if subjects is None else set(subjects)
        return {
            u.subject: team_tier(u.trusted, (g for g in grants if g.subject == u.subject), now)
            for u in users
            if wanted is None or u.subject in wanted
        }

    @staticmethod
    async def _enabled_fleet_admins(tx: _sh.RepositorySession) -> set[str]:
        return enabled_fleet_admins(await tx.list_users(), await tx.list_role_grants(), _sh.utcnow())

    @classmethod
    async def _require_an_enabled_fleet_admin_after(
        cls, tx: _sh.RepositorySession, before: set[str], subject: str
    ) -> None:
        if subject in before and not await cls._enabled_fleet_admins(tx):
            raise _sh.ConflictError(
                f"{subject!r} is the last enabled fleet admin; make someone else an admin before changing this"
            )

    async def set_user_tier(
        self,
        principal: _sh.Principal,
        subject: str,
        tier: TeamTier | str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> UserRecord:
        self._require_account_administration(principal)
        try:
            target = TeamTier(tier)
        except ValueError as exc:
            raise _sh.InputError(f"tier must be one of {', '.join(item.value for item in TeamTier)}") from exc
        scoped: _sh.rec.RoleGrant | None = None
        dropped_role: _sh.rec.Role | None = None
        if target is not TeamTier.ADMIN:
            if not org_id or not project_id:
                raise _sh.InputError(f"the {target.value} tier needs an org_id and a project_id for its project role")
            keep_role, dropped_role = (
                (_sh.rec.Role.PROJECT_OPERATOR, _sh.rec.Role.PROJECT_SUBMITTER)
                if target is TeamTier.TRUSTED
                else (_sh.rec.Role.PROJECT_SUBMITTER, _sh.rec.Role.PROJECT_OPERATOR)
            )
            try:
                scoped = _sh.rec.RoleGrant(role=keep_role, org_id=org_id, project_id=project_id)
            except ValueError as exc:
                raise _sh.InputError(str(exc)) from exc
        now = _sh.utcnow()
        async with self.repository.transaction() as tx:
            user = _sh.require_record(await tx.get_user(subject), "user", subject)
            grants = await tx.list_role_grants(subject=subject)
            old = team_tier(user.trusted, grants, now)
            admins_before = await self._enabled_fleet_admins(tx)
            added: list[str] = []
            removed: list[str] = []

            async def ensure(grant: _sh.rec.RoleGrant) -> None:
                rec_g = _sh.rec.RoleGrantRecord(
                    subject=subject, grant=grant, reason="tier", granted_by=principal.subject, granted_at=now
                )
                cur = next((g for g in grants if g.key == rec_g.key), None)
                if cur is None or cur.expires_at is not None or not cur.active_at(now):
                    await tx.put_role_grant(rec_g)
                    added.append(grant.role.value)

            if target is TeamTier.ADMIN:
                await ensure(_sh.rec.RoleGrant(role=_sh.rec.Role.FLEET_ADMIN))
            else:
                assert scoped is not None and dropped_role is not None
                for key in (
                    (subject, _sh.rec.Role.FLEET_ADMIN.value, "", ""),
                    (subject, dropped_role.value, org_id or "", project_id or ""),
                ):
                    if await tx.delete_role_grant(key):
                        removed.append(key[1])
                await ensure(scoped)
            await self._require_an_enabled_fleet_admin_after(tx, admins_before, subject)
            updated = user.model_copy(update={"trusted": target is TeamTier.TRUSTED, "updated_at": now})
            await tx.put_user(updated)
            s_org, s_proj = (None, None) if target is TeamTier.ADMIN else (org_id, project_id)
            await tx.append_event(
                _sh.build_audit_event(
                    actor=principal.subject,
                    org_id=s_org,
                    project_id=s_proj,
                    entity_type="user",
                    entity_id=subject,
                    action="user.tier_updated",
                    payload={
                        "subject": subject,
                        "old_tier": old.value,
                        "new_tier": target.value,
                        "org_id": s_org,
                        "project_id": s_proj,
                        "grants_added": [*added],
                        "grants_removed": [*removed],
                    },
                )
            )
            return updated

    async def set_user_disabled(self, principal: _sh.Principal, subject: str, *, disabled: bool) -> UserRecord:
        self._require_account_administration(principal)
        if disabled and subject == principal.subject:
            raise _sh.InputError("you cannot disable your own account")
        now = _sh.utcnow()
        async with self.repository.transaction() as tx:
            user = _sh.require_record(await tx.get_user(subject), "user", subject)
            admins_before = await self._enabled_fleet_admins(tx) if disabled else set()
            updated = user.model_copy(update={"disabled": disabled, "updated_at": now})
            await tx.put_user(updated)
            await self._require_an_enabled_fleet_admin_after(tx, admins_before, subject)
            if disabled:
                for record in await tx.list_api_tokens(subject=subject):
                    if record.revoked_at is None:
                        await tx.put_api_token(record.model_copy(update={"revoked_at": now}))
            await tx.append_event(
                _event(principal.subject, "user", subject, "user.disabled" if disabled else "user.enabled")
            )
            return updated


__all__ = ("INVITE_TTL", "AccountsMixin")
