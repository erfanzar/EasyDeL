# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.domain.governance import enabled_fleet_admins
from eyvan.server.service._control_plane import shared as s

_TENANT_FP_RESET = {"created_at": s.datetime.min, "updated_at": s.datetime.min, "created_by": ""}


class TenancyMixin:
    """Transactional tenancy and role-grant operations."""

    def _require_org_administration(self, principal: s.Principal, org_id: str) -> None:
        if not any(
            g.role == s.rec.Role.FLEET_ADMIN or (g.role == s.rec.Role.ORG_ADMIN and g.org_id == org_id)
            for g in principal.grants
        ):
            raise s.AuthorizationError(f"{principal.subject!r} lacks administration of organization {org_id!r}")

    async def register_organization(
        self, principal: s.Principal, organization: s.rec.OrganizationRecord, *, idempotency_key: str
    ) -> tuple[s.rec.OrganizationRecord, bool]:
        """Register or update a tenant organization (fleet admins only)."""
        self._auth(principal, s.Permission.MANAGE_FLEET)

        async def _apply(tx, _fp: str) -> tuple[s.rec.OrganizationRecord, str]:
            prev = await tx.get_organization(organization.id)
            upd = {
                "created_at": organization.created_at if prev is None else prev.created_at,
                "created_by": principal.subject if prev is None else prev.created_by,
                "updated_at": s.utcnow(),
            }
            stored = organization.model_copy(update=upd)
            await tx.put_organization(stored)
            act = "organization.registered" if prev is None else "organization.updated"
            ev = {"owner": stored.owner, "enabled": stored.enabled}
            await self._audit_scoped(tx, principal, "organization", stored.id, act, ev, scope=(stored.id, ""))
            return stored, stored.id

        return await s.run_idempotent_tx(
            self,
            scope=organization.id,
            operation="organization.register",
            idempotency_key=idempotency_key,
            fingerprint_payload=organization.model_copy(update=_TENANT_FP_RESET),
            load_existing=lambda tx, rid: tx.get_organization(rid),
            apply_fn=_apply,
            resource_type="organization",
        )

    async def list_organizations(self, principal: s.Principal) -> list[s.rec.OrganizationRecord]:
        async with self._read_session() as tx:
            orgs = await tx.list_organizations()
        if self._allows(principal, s.Permission.MANAGE_FLEET):
            return orgs
        visible = {g.org_id for g in principal.grants if g.org_id is not None}
        return [org for org in orgs if org.id in visible]

    async def get_organization(self, principal: s.Principal, org_id: str) -> s.rec.OrganizationRecord:
        self._auth(principal, s.Permission.READ, org_id, None)
        async with self._read_session() as tx:
            if (org := await tx.get_organization(org_id)) is None:
                raise s.NotFoundError(f"organization {org_id!r} is not registered")
            return org

    async def register_project(
        self,
        principal: s.Principal,
        project: s.rec.ProjectRecord,
        *,
        idempotency_key: str,
        preserve_callable_trust: bool = False,
    ) -> tuple[s.rec.ProjectRecord, bool]:
        """Register or update a project inside an existing organization."""
        self._require_org_administration(principal, project.org_id)
        scope = s._scope(project.org_id, project.id)
        norm = project.model_copy(update=_TENANT_FP_RESET)
        fp_data = (
            {"project": norm.model_dump(mode="json"), "preserve_callable_trust": True}
            if preserve_callable_trust
            else norm
        )
        key, fp = self._idemp_key_fp(idempotency_key, fp_data)
        async with self.repository.transaction() as tx:
            if await self._idempotent_resource(tx, scope, "project.register", key, fp) is not None:
                if (existing := await tx.get_project(project.org_id, project.id)) is None:
                    raise s.ConflictError("idempotency record points to a missing project")
                return existing, True
            if await tx.get_organization(project.org_id) is None:
                raise s.ConflictError(
                    f"organization {project.org_id!r} is not registered; register it before its projects"
                )
            prev = await tx.get_project(project.org_id, project.id)
            prev_trust = False if prev is None else prev.trusted_for_callables
            eff_trust = prev_trust if preserve_callable_trust else project.trusted_for_callables
            if eff_trust != prev_trust:
                self._auth(principal, s.Permission.MANAGE_FLEET)
            upd = {
                "trusted_for_callables": eff_trust,
                "created_at": project.created_at if prev is None else prev.created_at,
                "created_by": principal.subject if prev is None else prev.created_by,
                "updated_at": s.utcnow(),
            }
            stored = project.model_copy(update=upd)
            await tx.put_project(stored)
            await self._record_idempotency(tx, scope, "project.register", key, fp, "project", scope)
            act = "project.registered" if prev is None else "project.updated"
            ev = {
                "owner": stored.owner,
                "enabled": stored.enabled,
                "trusted_for_callables": stored.trusted_for_callables,
            }
            await self._audit_scoped(tx, principal, "project", scope, act, ev, scope=(stored.org_id, stored.id))
            return stored, False

    async def list_projects(self, principal: s.Principal, *, org_id: str) -> list[s.rec.ProjectRecord]:
        self._auth(principal, s.Permission.READ, org_id, None)
        async with self._read_session() as tx:
            return await tx.list_projects(org_id=org_id)

    async def _require_registered_scope(self, tx, org_id: str, project_id: str | None) -> None:
        if (org := await tx.get_organization(org_id)) is None:
            return
        if not org.enabled:
            raise s.ConflictError(f"organization {org_id!r} is disabled and accepts no new work")
        if not project_id:
            return
        if (proj := await tx.get_project(org_id, project_id)) is None:
            raise s.ConflictError(
                f"project {project_id!r} is not registered in organization {org_id!r}; register it or correct the scope"
            )
        if not proj.enabled:
            raise s.ConflictError(f"project {org_id}/{project_id} is disabled and accepts no new work")

    def _require_grant_administration(self, principal: s.Principal, grant: s.rec.RoleGrant) -> None:
        if grant.role is s.rec.Role.FLEET_ADMIN:
            self._auth(principal, s.Permission.MANAGE_FLEET)
        elif grant.role is s.rec.Role.ORG_ADMIN:
            self._require_org_administration(principal, grant.org_id or "")
        else:
            self._auth(principal, s.Permission.MANAGE_PROJECT, grant.org_id, grant.project_id)

    async def issue_role_grant(
        self, principal: s.Principal, record: s.rec.RoleGrantRecord, *, idempotency_key: str
    ) -> tuple[s.rec.RoleGrantRecord, bool]:
        """Grant a role durably."""
        self._require_grant_administration(principal, record.grant)
        scope = ":".join(record.key)

        async def _load(tx, _rid: str) -> s.rec.RoleGrantRecord | None:
            return next((i for i in await tx.list_role_grants(subject=record.subject) if i.key == record.key), None)

        async def _apply(tx, _fp: str) -> tuple[s.rec.RoleGrantRecord, str]:
            stored = record.model_copy(update={"granted_by": principal.subject, "granted_at": s.utcnow()})
            await tx.put_role_grant(stored)
            ev = {
                "subject": stored.subject,
                "role": stored.grant.role.value,
                "expires_at": None if stored.expires_at is None else stored.expires_at.isoformat(),
                "reason": stored.reason,
            }
            sc = (stored.grant.org_id, stored.grant.project_id)
            await self._audit_scoped(tx, principal, "role_grant", scope, "grant.issued", ev, scope=sc)
            return stored, scope

        return await s.run_idempotent_tx(
            self,
            scope=scope,
            operation="grant.issue",
            idempotency_key=idempotency_key,
            fingerprint_payload=record.model_copy(update={"granted_at": s.datetime.min, "granted_by": ""}),
            load_existing=_load,
            apply_fn=_apply,
            resource_type="role_grant",
            missing_label="role grant",
        )

    async def revoke_role_grant(self, principal: s.Principal, record_key: tuple[str, str, str, str]) -> bool:
        """Withdraw a durable grant while preventing removal of the last enabled fleet admin."""
        subject, role, org_id, project_id = record_key
        try:
            grant = s.rec.RoleGrant(role=s.rec.Role(role), org_id=org_id or None, project_id=project_id or None)
        except ValueError as exc:
            raise s.InputError(str(exc)) from exc
        self._require_grant_administration(principal, grant)
        async with self.repository.transaction() as tx:
            guard = getattr(self, "governance_enabled", False) and grant.role is s.rec.Role.FLEET_ADMIN
            before = (
                enabled_fleet_admins(await tx.list_users(), await tx.list_role_grants(), s.utcnow()) if guard else set()
            )
            removed = await tx.delete_role_grant(record_key)
            if (
                removed
                and subject in before
                and not enabled_fleet_admins(await tx.list_users(), await tx.list_role_grants(), s.utcnow())
            ):
                raise s.ConflictError(
                    f"{subject!r} is the last enabled fleet admin; make someone else an admin before revoking this"
                )
            if removed:
                sc = (grant.org_id, grant.project_id)
                await self._audit_scoped(
                    tx,
                    principal,
                    "role_grant",
                    ":".join(record_key),
                    "grant.revoked",
                    {"subject": subject, "role": role},
                    scope=sc,
                )
            return removed

    async def list_role_grants(
        self, principal: s.Principal, *, subject: str | None = None, org_id: str | None = None
    ) -> list[s.rec.RoleGrantRecord]:
        async with self.repository.transaction() as tx:
            grants = await tx.list_role_grants(subject=subject)
        if self._allows(principal, s.Permission.MANAGE_FLEET):
            return [i for i in grants if org_id is None or i.grant.org_id == org_id]
        orgs = {g.org_id for g in principal.grants if g.org_id is not None and g.role is s.rec.Role.ORG_ADMIN}
        projects = {
            (g.org_id, g.project_id)
            for g in principal.grants
            if g.org_id is not None and g.role is s.rec.Role.PROJECT_ADMIN and g.project_id is not None
        }
        visible = orgs | {o for o, _ in projects}
        return [
            i
            for i in grants
            if i.grant.org_id in visible
            and (org_id is None or i.grant.org_id == org_id)
            and (
                i.grant.org_id in orgs or i.grant.project_id is None or (i.grant.org_id, i.grant.project_id) in projects
            )
        ]

    async def active_grants_for(self, subject: str, *, now: s.datetime | None = None) -> tuple[s.rec.RoleGrant, ...]:
        moment = now or s.utcnow()
        async with s.read_view(self.repository) as tx:
            grants = await tx.list_role_grants(subject=subject)
        return tuple(i.grant for i in grants if i.active_at(moment))
